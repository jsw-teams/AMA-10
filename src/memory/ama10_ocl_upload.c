#include "ama10_ocl_upload.h"

#include <stdio.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef struct ama10_ocl_upload_quarantine_entry {
    struct ama10_ocl_upload_quarantine_entry *next;
    uint64_t ctx_identity;
    void *context_handle;
    void *queue_handle;
    uint8_t *bytes;
    size_t capacity;
    uint64_t chunk_id;
    uint64_t record_id;
    uint64_t generation;
} ama10_ocl_upload_quarantine_entry_t;

/* A failed queue fence must not drop the last owner of an in-flight host source. */
static ama10_ocl_upload_quarantine_entry_t *g_upload_quarantine;
static atomic_flag g_upload_quarantine_lock = ATOMIC_FLAG_INIT;

static uint64_t upload_hash(const uint8_t *bytes, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < count; ++i) {
        h ^= (uint64_t)bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void upload_release_event(ama10_ocl_upload_chunk_t *chunk) {
    if (chunk && chunk->final_event) {
        ama10_ocl_release_event(chunk->final_event);
        chunk->final_event = NULL;
        chunk->queued_ticket.final_event = NULL;
    }
}

static void upload_record_failure(ama10_ocl_upload_chunk_t *chunk) {
    if (!chunk) return;
    chunk->last_failure.valid = 1;
    chunk->last_failure.generation = chunk->generation;
    chunk->last_failure.chunk_id = chunk->chunk_id;
    chunk->last_failure.record_id = chunk->record_id;
    chunk->last_failure.checksum = chunk->checksum;
    chunk->last_failure.last_error = chunk->last_error;
    chunk->last_failure.opencl_status = chunk->opencl_status;
    chunk->last_failure.wait_api_status = chunk->wait_api_status;
    chunk->last_failure.event_info_status = chunk->event_info_status;
    chunk->last_failure.event_execution_status = chunk->event_execution_status;
    chunk->last_failure.fence_status = chunk->fence_status;
    chunk->last_failure.failure_stage = chunk->failure_stage;
}

static int upload_reject_build(ama10_ocl_upload_chunk_t *chunk, int error) {
    if (chunk && chunk->state == AMA10_OCL_UPLOAD_BUILDING) {
        chunk->last_error = error;
        chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_VALIDATION;
        chunk->state = AMA10_OCL_UPLOAD_FAILED;
        chunk->host_safe = 1;
        upload_record_failure(chunk);
    }
    return error;
}

static int upload_ticket_matches(const ama10_ocl_upload_chunk_t *chunk,
                                 const ama10_ocl_upload_ticket_t *ticket) {
    return chunk && ticket && chunk->state == AMA10_OCL_UPLOAD_QUEUED &&
        ticket->generation == chunk->generation &&
        ticket->chunk_id == chunk->chunk_id && ticket->chunk_id == chunk->queued_ticket.chunk_id &&
        ticket->record_id == chunk->record_id && ticket->record_id == chunk->queued_ticket.record_id &&
        ticket->checksum == chunk->checksum && ticket->checksum == chunk->queued_ticket.checksum &&
        ticket->final_event && ticket->final_event == chunk->final_event &&
        ticket->final_event == chunk->queued_ticket.final_event;
}

static int upload_quarantine_host(ama10_ocl_upload_chunk_t *chunk) {
    if (!chunk || !chunk->host_allocation || !chunk->host_bytes) return 0;
    ama10_ocl_upload_quarantine_entry_t *entry =
        (ama10_ocl_upload_quarantine_entry_t *)chunk->host_allocation;
    entry->ctx_identity = chunk->ctx ? chunk->ctx->identity : 0;
    entry->context_handle = chunk->ctx ? chunk->ctx->context : NULL;
    entry->queue_handle = chunk->ctx ? chunk->ctx->queue : NULL;
    entry->bytes = chunk->host_bytes;
    entry->capacity = chunk->capacity;
    entry->chunk_id = chunk->chunk_id;
    entry->record_id = chunk->record_id;
    entry->generation = chunk->generation;
    while (atomic_flag_test_and_set_explicit(&g_upload_quarantine_lock, memory_order_acquire)) { }
    entry->next = g_upload_quarantine;
    g_upload_quarantine = entry;
    atomic_flag_clear_explicit(&g_upload_quarantine_lock, memory_order_release);
    chunk->host_bytes = NULL;
    chunk->host_allocation = NULL;
    return 1;
}

int ama10_ocl_upload_quarantine_reap(ama10_ocl_ctx_t *ctx, size_t *out_reaped,
                                     int *out_finish_status) {
    if (out_reaped) *out_reaped = 0;
    if (out_finish_status) *out_finish_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !ctx->identity || !ctx->context || !ctx->queue || !out_reaped)
        return -1;
    /* Fence only the cohort detached under lock; later quarantine entries stay isolated for a later reap. */
    ama10_ocl_upload_quarantine_entry_t *pending = NULL;
    while (atomic_flag_test_and_set_explicit(&g_upload_quarantine_lock, memory_order_acquire)) { }
    ama10_ocl_upload_quarantine_entry_t **link = &g_upload_quarantine;
    while (*link) {
        ama10_ocl_upload_quarantine_entry_t *entry = *link;
        if (entry->ctx_identity == ctx->identity && entry->context_handle == ctx->context &&
            entry->queue_handle == ctx->queue) {
            *link = entry->next;
            entry->next = pending;
            pending = entry;
        } else {
            link = &entry->next;
        }
    }
    atomic_flag_clear_explicit(&g_upload_quarantine_lock, memory_order_release);

    int finish_status = INT32_MIN;
    int finish_rc = ama10_ocl_finish_status(ctx, &finish_status);
    if (out_finish_status) *out_finish_status = finish_status;
    if (finish_rc != 0) {
        while (atomic_flag_test_and_set_explicit(&g_upload_quarantine_lock, memory_order_acquire)) { }
        while (pending) {
            ama10_ocl_upload_quarantine_entry_t *entry = pending;
            pending = entry->next;
            entry->next = g_upload_quarantine;
            g_upload_quarantine = entry;
        }
        atomic_flag_clear_explicit(&g_upload_quarantine_lock, memory_order_release);
        return -2;
    }

    size_t count = 0;
    while (pending) {
        ama10_ocl_upload_quarantine_entry_t *entry = pending;
        pending = entry->next;
        free(entry);
        ++count;
    }
    *out_reaped = count;
    return 0;
}

static int upload_fail_and_fence(ama10_ocl_upload_chunk_t *chunk) {
    int fence_status = INT32_MIN;
    int fence_rc = -1;
    if (chunk && chunk->ctx) fence_rc = ama10_ocl_finish_status(chunk->ctx, &fence_status);
    if (!chunk) return -1;
    chunk->state = AMA10_OCL_UPLOAD_FAILED;
    if (chunk->last_error == 0) chunk->last_error = -1;
    chunk->fence_status = fence_status;
    if (fence_rc == 0) {
        chunk->host_safe = 1;
        upload_release_event(chunk);
    } else {
        chunk->host_safe = 0;
    }
    upload_record_failure(chunk);
    return -1;
}

int ama10_ocl_upload_chunk_init(ama10_ocl_upload_chunk_t *chunk, ama10_ocl_ctx_t *ctx,
                                size_t field_capacity, size_t byte_capacity) {
    if (!chunk || !ctx || !ctx->initialized || field_capacity == 0 ||
        field_capacity > AMA10_OCL_UPLOAD_MAX_FIELDS || byte_capacity == 0 ||
        byte_capacity > SIZE_MAX - sizeof(ama10_ocl_upload_quarantine_entry_t)) return -1;
    memset(chunk, 0, sizeof(*chunk));
    chunk->host_allocation = malloc(sizeof(ama10_ocl_upload_quarantine_entry_t) + byte_capacity);
    if (!chunk->host_allocation) return -2;
    memset(chunk->host_allocation, 0, sizeof(ama10_ocl_upload_quarantine_entry_t));
    chunk->host_bytes = (uint8_t *)chunk->host_allocation + sizeof(ama10_ocl_upload_quarantine_entry_t);
    chunk->ctx = ctx;
    chunk->capacity = byte_capacity;
    chunk->field_capacity = field_capacity;
    chunk->generation = 1;
    chunk->state = AMA10_OCL_UPLOAD_BUILDING;
    chunk->host_safe = 1;
    chunk->opencl_status = INT32_MIN;
    chunk->wait_api_status = INT32_MIN;
    chunk->event_info_status = INT32_MIN;
    chunk->event_execution_status = INT32_MIN;
    chunk->fence_status = INT32_MIN;
    return 0;
}

int ama10_ocl_upload_chunk_set_identity(ama10_ocl_upload_chunk_t *chunk,
                                        uint64_t chunk_id, uint64_t record_id) {
    if (!chunk) return -1;
    if (chunk->state != AMA10_OCL_UPLOAD_BUILDING || chunk->field_count != 0)
        return upload_reject_build(chunk, -1);
    chunk->chunk_id = chunk_id;
    chunk->record_id = record_id;
    chunk->identity_set = 1;
    return 0;
}

int ama10_ocl_upload_chunk_add(ama10_ocl_upload_chunk_t *chunk, ama10_cl_mem_t destination,
                               size_t destination_offset, size_t destination_capacity,
                               const void *source, size_t byte_count) {
    if (!chunk) return -1;
    if (chunk->state != AMA10_OCL_UPLOAD_BUILDING || !chunk->identity_set || !destination ||
        !source || byte_count == 0 || chunk->field_count >= chunk->field_capacity ||
        chunk->used > chunk->capacity || byte_count > chunk->capacity - chunk->used ||
        destination_offset > destination_capacity || byte_count > destination_capacity - destination_offset) {
        return upload_reject_build(chunk, -1);
    }

    size_t actual_capacity = 0;
    int mem_info_status = INT32_MIN;
    if (ama10_ocl_mem_size(chunk->ctx, destination, &actual_capacity, &mem_info_status) != 0) {
        chunk->opencl_status = mem_info_status;
        return upload_reject_build(chunk, -1);
    }
    chunk->opencl_status = mem_info_status;
    if (destination_capacity > actual_capacity || destination_offset > actual_capacity ||
        byte_count > actual_capacity - destination_offset) return upload_reject_build(chunk, -1);

    size_t host_offset = chunk->used;
    memcpy(chunk->host_bytes + host_offset, source, byte_count);
    ama10_ocl_upload_field_t *field = &chunk->fields[chunk->field_count++];
    field->destination = destination;
    field->destination_offset = destination_offset;
    field->destination_capacity = destination_capacity;
    field->host_offset = host_offset;
    field->byte_count = byte_count;
    field->checksum = upload_hash(chunk->host_bytes + host_offset, byte_count);
    chunk->used += byte_count;
    chunk->last_error = 0;
    chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_NONE;
    return 0;
}

int ama10_ocl_upload_chunk_submit(ama10_ocl_upload_chunk_t *chunk,
                                  ama10_ocl_upload_ticket_t *out_ticket) {
    if (out_ticket) memset(out_ticket, 0, sizeof(*out_ticket));
    if (!chunk || !chunk->ctx || chunk->state != AMA10_OCL_UPLOAD_BUILDING ||
        !chunk->identity_set || chunk->field_count == 0 || chunk->used == 0 || !chunk->host_safe || !out_ticket)
        return upload_reject_build(chunk, -1);
    chunk->checksum = upload_hash(chunk->host_bytes, chunk->used);
    for (size_t i = 0; i < chunk->field_count; ++i) {
        ama10_ocl_upload_field_t *field = &chunk->fields[i];
        int last = (i + 1 == chunk->field_count);
        int rc, cl_status = INT32_MIN;
        chunk->host_safe = 0;
        if (last) {
            rc = ama10_ocl_h2d_compute_event(chunk->ctx, field->destination,
                                             field->destination_offset,
                                             chunk->host_bytes + field->host_offset,
                                             field->byte_count, &chunk->final_event, &cl_status);
        } else {
            rc = ama10_ocl_h2d_compute_status(chunk->ctx, field->destination,
                                              field->destination_offset,
                                              chunk->host_bytes + field->host_offset,
                                              field->byte_count, &cl_status);
        }
        if (rc != 0) {
            chunk->last_error = rc;
            chunk->opencl_status = cl_status;
            chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_ENQUEUE;
            return upload_fail_and_fence(chunk);
        }
    }
    if (!chunk->final_event) {
        chunk->last_error = -2;
        chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_ENQUEUE;
        return upload_fail_and_fence(chunk);
    }
    int flush_status = INT32_MIN;
    if (ama10_ocl_flush_status(chunk->ctx, &flush_status) != 0) {
        chunk->last_error = -3;
        chunk->opencl_status = flush_status;
        chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_FLUSH;
        return upload_fail_and_fence(chunk);
    }
    chunk->state = AMA10_OCL_UPLOAD_QUEUED;
    chunk->queued_ticket.generation = chunk->generation;
    chunk->queued_ticket.chunk_id = chunk->chunk_id;
    chunk->queued_ticket.record_id = chunk->record_id;
    chunk->queued_ticket.checksum = chunk->checksum;
    chunk->queued_ticket.final_event = chunk->final_event;
    *out_ticket = chunk->queued_ticket;
    return 0;
}

int ama10_ocl_upload_chunk_wait(ama10_ocl_upload_chunk_t *chunk,
                                const ama10_ocl_upload_ticket_t *ticket) {
    if (!chunk || !chunk->ctx) return -1;
    if (!upload_ticket_matches(chunk, ticket)) return -2;

    int execution_status = INT32_MIN, wait_status = INT32_MIN, info_status = INT32_MIN;
    int wait_rc = ama10_ocl_event_wait_status(chunk->ctx, chunk->final_event,
                                              &execution_status, &wait_status, &info_status);
    chunk->event_execution_status = execution_status;
    chunk->wait_api_status = wait_status;
    chunk->event_info_status = info_status;
    chunk->opencl_status = (wait_status != 0 && wait_status != INT32_MIN) ? wait_status : info_status;
    if (wait_rc != 0) {
        chunk->last_error = wait_rc;
        chunk->failure_stage = (wait_status == 0 && (info_status != 0 || execution_status != 0))
            ? AMA10_OCL_UPLOAD_STAGE_EVENT_STATUS : AMA10_OCL_UPLOAD_STAGE_WAIT;
        return upload_fail_and_fence(chunk);
    }
    if (upload_hash(chunk->host_bytes, chunk->used) != chunk->checksum) {
        chunk->last_error = -5;
        chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_CHECKSUM;
        return upload_fail_and_fence(chunk);
    }
    chunk->host_safe = 1;
    chunk->state = AMA10_OCL_UPLOAD_COMPLETED;
    upload_release_event(chunk);
    return 0;
}

int ama10_ocl_upload_chunk_reset(ama10_ocl_upload_chunk_t *chunk) {
    if (!chunk || !chunk->host_bytes || !chunk->host_safe || chunk->final_event ||
        (chunk->state != AMA10_OCL_UPLOAD_COMPLETED && chunk->state != AMA10_OCL_UPLOAD_FAILED) ||
        (chunk->state == AMA10_OCL_UPLOAD_FAILED && !chunk->host_safe) ||
        chunk->generation == UINT64_MAX) return -1;
    memset(chunk->fields, 0, sizeof(chunk->fields));
    chunk->used = 0;
    chunk->field_count = 0;
    chunk->chunk_id = 0;
    chunk->record_id = 0;
    chunk->identity_set = 0;
    chunk->checksum = 0;
    chunk->last_error = 0;
    chunk->opencl_status = INT32_MIN;
    chunk->wait_api_status = INT32_MIN;
    chunk->event_info_status = INT32_MIN;
    chunk->event_execution_status = INT32_MIN;
    chunk->fence_status = INT32_MIN;
    memset(&chunk->queued_ticket, 0, sizeof(chunk->queued_ticket));
    chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_NONE;
    ++chunk->generation;
    chunk->state = AMA10_OCL_UPLOAD_BUILDING;
    return 0;
}

int ama10_ocl_upload_chunk_destroy(ama10_ocl_upload_chunk_t *chunk) {
    if (!chunk) return 0;
    if (!chunk->host_bytes && chunk->state == AMA10_OCL_UPLOAD_EMPTY) return 0;
    int rc = 0;
    if (chunk->state == AMA10_OCL_UPLOAD_QUEUED) rc = -1;
    if (!chunk->host_safe && chunk->ctx) {
        int fence_status = INT32_MIN;
        if (ama10_ocl_finish_status(chunk->ctx, &fence_status) == 0) {
            chunk->fence_status = fence_status;
            chunk->host_safe = 1;
        }
    }
    if (!chunk->host_safe) {
        if (chunk->failure_stage == AMA10_OCL_UPLOAD_STAGE_NONE)
            chunk->failure_stage = AMA10_OCL_UPLOAD_STAGE_DESTROY;
        if (chunk->last_error == 0) chunk->last_error = -6;
        upload_record_failure(chunk);
        if (!upload_quarantine_host(chunk)) return -3;
        upload_release_event(chunk);
        chunk->state = AMA10_OCL_UPLOAD_FAILED;
        return -2;
    }
    upload_release_event(chunk);
    free(chunk->host_allocation);
    memset(chunk, 0, sizeof(*chunk));
    return rc;
}

int ama10_ocl_upload_chunk_self_test(ama10_ocl_ctx_t *ctx) {
    if (!ctx || !ctx->initialized) return -1;
    ama10_cl_mem_t device = ama10_ocl_alloc(ctx, 32);
    if (!device) return -2;

    int cs = 0, cl = 3, cc = 1;
    ama10_ocl_upload_chunk_t bad_chunk;
    memset(&bad_chunk, 0, sizeof(bad_chunk));
    if (ama10_ocl_upload_chunk_init(&bad_chunk, ctx, 1, 8) != 0 ||
        ama10_ocl_upload_chunk_set_identity(&bad_chunk, 99, 7) != 0) {
        (void)ama10_ocl_upload_chunk_destroy(&bad_chunk);
        ama10_ocl_free(ctx, &device, 32);
        return -3;
    }
    uint64_t bad_generation = bad_chunk.generation, bad_checksum = bad_chunk.checksum;
    int bad_add_rc = ama10_ocl_upload_chunk_add(&bad_chunk, device, 0, 33, &cc, sizeof(cc));
    ama10_ocl_upload_ticket_t rejected_ticket;
    memset(&rejected_ticket, 0, sizeof(rejected_ticket));
    int failed_submit_rc = ama10_ocl_upload_chunk_submit(&bad_chunk, &rejected_ticket);
    int bad_ok = bad_add_rc != 0 && bad_chunk.state == AMA10_OCL_UPLOAD_FAILED &&
        failed_submit_rc != 0 && bad_chunk.state == AMA10_OCL_UPLOAD_FAILED &&
        bad_chunk.failure_stage == AMA10_OCL_UPLOAD_STAGE_VALIDATION &&
        bad_chunk.field_count == 0 && bad_chunk.used == 0 &&
        bad_chunk.generation == bad_generation && bad_chunk.checksum == bad_checksum &&
        bad_chunk.last_failure.valid && bad_chunk.last_failure.generation == bad_generation &&
        bad_chunk.last_failure.chunk_id == 99 && bad_chunk.last_failure.record_id == 7 &&
        bad_chunk.last_failure.failure_stage == AMA10_OCL_UPLOAD_STAGE_VALIDATION &&
        bad_chunk.last_failure.opencl_status == 0;
    ama10_ocl_upload_failure_record_t saved_failure = bad_chunk.last_failure;
    if (!bad_ok || ama10_ocl_upload_chunk_reset(&bad_chunk) != 0 ||
        bad_chunk.state != AMA10_OCL_UPLOAD_BUILDING || bad_chunk.generation != bad_generation + 1 ||
        !bad_chunk.last_failure.valid || bad_chunk.last_failure.generation != saved_failure.generation ||
        bad_chunk.last_failure.chunk_id != saved_failure.chunk_id ||
        bad_chunk.last_failure.failure_stage != saved_failure.failure_stage ||
        ama10_ocl_upload_chunk_set_identity(&bad_chunk, 100, 8) != 0 ||
        ama10_ocl_upload_chunk_add(&bad_chunk, device, 24, 32, &cc, sizeof(cc)) != 0) {
        (void)ama10_ocl_upload_chunk_destroy(&bad_chunk);
        ama10_ocl_free(ctx, &device, 32);
        return -4;
    }
    ama10_ocl_upload_ticket_t recovery_ticket;
    memset(&recovery_ticket, 0, sizeof(recovery_ticket));
    if (ama10_ocl_upload_chunk_submit(&bad_chunk, &recovery_ticket) != 0 ||
        ama10_ocl_upload_chunk_wait(&bad_chunk, &recovery_ticket) != 0 ||
        bad_chunk.state != AMA10_OCL_UPLOAD_COMPLETED || !bad_chunk.last_failure.valid ||
        bad_chunk.last_failure.generation != saved_failure.generation ||
        bad_chunk.last_failure.chunk_id != saved_failure.chunk_id) {
        (void)ama10_ocl_upload_chunk_destroy(&bad_chunk);
        ama10_ocl_free(ctx, &device, 32);
        return -5;
    }
    int range_rc = -1;
    ama10_ocl_upload_chunk_t range_chunk;
    memset(&range_chunk, 0, sizeof(range_chunk));
    if (ama10_ocl_upload_chunk_init(&range_chunk, ctx, 1, 8) == 0 &&
        ama10_ocl_upload_chunk_set_identity(&range_chunk, 101, 9) == 0)
        range_rc = ama10_ocl_upload_chunk_add(&range_chunk, device, 31, 32, &cc, sizeof(cc));
    int range_ok = range_rc != 0 && range_chunk.state == AMA10_OCL_UPLOAD_FAILED &&
        range_chunk.field_count == 0 && range_chunk.used == 0 &&
        range_chunk.last_failure.valid && range_chunk.last_failure.failure_stage == AMA10_OCL_UPLOAD_STAGE_VALIDATION;
    int range_destroy_rc = ama10_ocl_upload_chunk_destroy(&range_chunk);
    if (!range_ok || range_destroy_rc != 0) {
        (void)ama10_ocl_upload_chunk_destroy(&bad_chunk);
        ama10_ocl_free(ctx, &device, 32);
        return -6;
    }
    uint8_t recovery_readback[4];
    if (ama10_ocl_d2h(ctx, recovery_readback, device, 24, sizeof(cc)) != 0 ||
        memcmp(recovery_readback, &cc, sizeof(cc)) != 0) {
        (void)ama10_ocl_upload_chunk_destroy(&bad_chunk);
        ama10_ocl_free(ctx, &device, 32);
        return -7;
    }
    fprintf(stderr, "[UPLOAD-SELF-TEST] failed-reset-recovery PASS failed_gen=%llu failed_chunk=%llu failure_stage=%d failure_cl=%d recovered_gen=%llu retained_failure=%d failed-submit=reject overclaim=reject range=reject\n",
            (unsigned long long)saved_failure.generation,
            (unsigned long long)saved_failure.chunk_id,
            (int)saved_failure.failure_stage, saved_failure.opencl_status,
            (unsigned long long)bad_chunk.generation, bad_chunk.last_failure.valid);
    if (ama10_ocl_upload_chunk_destroy(&bad_chunk) != 0) {
        ama10_ocl_free(ctx, &device, 32);
        return -8;
    }

    ama10_ocl_upload_chunk_t chunk;
    memset(&chunk, 0, sizeof(chunk));
    if (ama10_ocl_upload_chunk_init(&chunk, ctx, 4, 32) != 0) {
        ama10_ocl_free(ctx, &device, 32);
        return -9;
    }

    uint16_t cell_source[3] = {0x0041u, 0x00e2u, 0x0082u};
    const uint16_t cell_expected[3] = {0x0041u, 0x00e2u, 0x0082u};
    int rc = 0;
    uint8_t readback[32], expected[32];
    memset(expected, 0, sizeof(expected));
    memcpy(expected, cell_expected, sizeof(cell_expected));
    memcpy(expected + 8, &cs, sizeof(cs));
    memcpy(expected + 12, &cl, sizeof(cl));
    memcpy(expected + 16, &cc, sizeof(cc));

    if (ama10_ocl_upload_chunk_set_identity(&chunk, 1, 0) != 0) rc = -6;
    if (rc == 0 && (ama10_ocl_zero(ctx, device, 0, sizeof(readback)) != 0 ||
                    ama10_ocl_upload_chunk_add(&chunk, device, 0, 32, cell_source, sizeof(cell_source)) != 0 ||
                    ama10_ocl_upload_chunk_add(&chunk, device, 8, 32, &cs, sizeof(cs)) != 0 ||
                    ama10_ocl_upload_chunk_add(&chunk, device, 12, 32, &cl, sizeof(cl)) != 0 ||
                    ama10_ocl_upload_chunk_add(&chunk, device, 16, 32, &cc, sizeof(cc)) != 0)) rc = -6;

    /* add() owns bytes before enqueue: mutate every source after deep-copy. */
    memset(cell_source, 0, sizeof(cell_source));
    cs = -1; cl = -1; cc = -1;
    uint64_t generation1 = chunk.generation;
    ama10_ocl_upload_ticket_t ticket1;
    memset(&ticket1, 0, sizeof(ticket1));
    if (rc == 0 && ama10_ocl_upload_chunk_submit(&chunk, &ticket1) != 0) rc = -7;
    if (rc == 0) {
        uint64_t queued_checksum = chunk.checksum;
        ama10_ocl_upload_ticket_t wrong_ticket = ticket1;
        ++wrong_ticket.chunk_id;
        if (chunk.state != AMA10_OCL_UPLOAD_QUEUED || chunk.chunk_id != 1 || chunk.record_id != 0 ||
            ticket1.generation != generation1 || ticket1.chunk_id != chunk.chunk_id ||
            ticket1.record_id != chunk.record_id || ticket1.checksum != queued_checksum ||
            ama10_ocl_upload_chunk_wait(&chunk, &wrong_ticket) != -2 ||
            chunk.state != AMA10_OCL_UPLOAD_QUEUED || chunk.generation != generation1 ||
            chunk.checksum != queued_checksum ||
            ama10_ocl_upload_chunk_reset(&chunk) == 0 || chunk.state != AMA10_OCL_UPLOAD_QUEUED ||
            chunk.generation != generation1 || chunk.checksum != queued_checksum) rc = -8;
    }
    if (rc == 0) {
        uint64_t checksum_before_wait = chunk.checksum;
        int first_wait_rc = ama10_ocl_upload_chunk_wait(&chunk, &ticket1);
        int checksum_matches = upload_hash(chunk.host_bytes, chunk.used) == checksum_before_wait;
        fprintf(stderr, "[UPLOAD-SELF-TEST-DIAG] wait_rc=%d state=%d host_safe=%d exec=%d wait_api=%d info=%d cl=%d fence=%d stage=%d checksum_before=%016llx checksum_after=%016llx checksum_matches=%d last_error=%d\n",
                first_wait_rc, (int)chunk.state, chunk.host_safe, chunk.event_execution_status,
                chunk.wait_api_status, chunk.event_info_status, chunk.opencl_status, chunk.fence_status,
                (int)chunk.failure_stage, (unsigned long long)checksum_before_wait,
                (unsigned long long)chunk.checksum, checksum_matches, chunk.last_error);
        if (first_wait_rc != 0 || chunk.state != AMA10_OCL_UPLOAD_COMPLETED || chunk.host_safe != 1 ||
            chunk.wait_api_status != 0 || chunk.event_info_status != 0 ||
            chunk.event_execution_status != 0 || !checksum_matches) rc = -9;
    }
    if (rc == 0 && (ama10_ocl_d2h(ctx, readback, device, 0, sizeof(readback)) != 0 ||
                    memcmp(readback, expected, sizeof(expected)) != 0)) rc = -10;

    if (rc == 0 && (ama10_ocl_upload_chunk_reset(&chunk) != 0 || chunk.generation != generation1 + 1 ||
                    ama10_ocl_upload_chunk_set_identity(&chunk, 2, 3) != 0)) rc = -11;
    uint32_t second = 0x1142aaffu, second_expected = second;
    if (rc == 0 && ama10_ocl_upload_chunk_add(&chunk, device, 28, 32, &second, sizeof(second)) != 0) rc = -12;
    ama10_ocl_upload_ticket_t ticket2;
    memset(&ticket2, 0, sizeof(ticket2));
    if (rc == 0 && (ama10_ocl_upload_chunk_submit(&chunk, &ticket2) != 0 ||
                    ama10_ocl_upload_chunk_wait(&chunk, &ticket2) != 0)) rc = -13;
    if (rc == 0 && (ama10_ocl_d2h(ctx, readback, device, 28, sizeof(second_expected)) != 0 ||
                    memcmp(readback, &second_expected, sizeof(second_expected)) != 0)) rc = -14;

    if (rc == 0) {
        printf("[UPLOAD-SELF-TEST] PASS chunk=%llu record=%llu generation=%llu checksum=%016llx stage=%d cl=%d wait=%d info=%d exec=%d fence=%d bounds=reject ticket-mismatch=reject queued-reuse=reject\n",
               (unsigned long long)ticket2.chunk_id, (unsigned long long)ticket2.record_id,
               (unsigned long long)ticket2.generation, (unsigned long long)ticket2.checksum,
               (int)chunk.failure_stage, chunk.opencl_status, chunk.wait_api_status,
               chunk.event_info_status, chunk.event_execution_status, chunk.fence_status);
    }

    int destroy_rc = ama10_ocl_upload_chunk_destroy(&chunk);
    if (destroy_rc != 0 && rc == 0) rc = -16;
    ama10_ocl_free(ctx, &device, 32);
    return rc;
}

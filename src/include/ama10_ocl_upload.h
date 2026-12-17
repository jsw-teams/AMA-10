/* Owner-managed, event-checked OpenCL host-to-device upload chunks. */
#ifndef AMA10_OCL_UPLOAD_H
#define AMA10_OCL_UPLOAD_H

#include "ama10_opencl.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_OCL_UPLOAD_MAX_FIELDS 8

typedef enum {
    AMA10_OCL_UPLOAD_EMPTY = 0,
    AMA10_OCL_UPLOAD_BUILDING = 1,
    AMA10_OCL_UPLOAD_QUEUED = 2,
    AMA10_OCL_UPLOAD_COMPLETED = 3,
    AMA10_OCL_UPLOAD_FAILED = 4
} ama10_ocl_upload_state_t;

typedef enum {
    AMA10_OCL_UPLOAD_STAGE_NONE = 0,
    AMA10_OCL_UPLOAD_STAGE_VALIDATION = 1,
    AMA10_OCL_UPLOAD_STAGE_ENQUEUE = 2,
    AMA10_OCL_UPLOAD_STAGE_FLUSH = 3,
    AMA10_OCL_UPLOAD_STAGE_WAIT = 4,
    AMA10_OCL_UPLOAD_STAGE_EVENT_STATUS = 5,
    AMA10_OCL_UPLOAD_STAGE_CHECKSUM = 6,
    AMA10_OCL_UPLOAD_STAGE_FENCE = 7,
    AMA10_OCL_UPLOAD_STAGE_DESTROY = 8
} ama10_ocl_upload_failure_stage_t;

typedef struct {
    ama10_cl_mem_t destination;
    size_t destination_offset;
    size_t destination_capacity;
    size_t host_offset;
    size_t byte_count;
    uint64_t checksum;
} ama10_ocl_upload_field_t;

/* A completion ticket is bound to one queued chunk and its final same-queue event. */
typedef struct {
    uint64_t generation;
    uint64_t chunk_id;
    uint64_t record_id;
    uint64_t checksum;
    ama10_cl_event_t final_event; /* Borrowed from the chunk; valid until wait returns. */
} ama10_ocl_upload_ticket_t;

typedef struct {
    int valid;
    uint64_t generation;
    uint64_t chunk_id;
    uint64_t record_id;
    uint64_t checksum;
    int last_error;
    int opencl_status;
    int wait_api_status;
    int event_info_status;
    int event_execution_status;
    int fence_status;
    ama10_ocl_upload_failure_stage_t failure_stage;
} ama10_ocl_upload_failure_record_t;

/* The chunk owns host_bytes until its final same-queue event is complete. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    void *host_allocation;
    uint8_t *host_bytes;
    size_t capacity;
    size_t used;
    size_t field_capacity;
    size_t field_count;
    ama10_ocl_upload_field_t fields[AMA10_OCL_UPLOAD_MAX_FIELDS];
    ama10_cl_event_t final_event;
    uint64_t chunk_id;
    uint64_t record_id;
    int identity_set;
    uint64_t generation;
    uint64_t checksum;
    int last_error;
    int opencl_status;
    int wait_api_status;
    int event_info_status;
    int event_execution_status;
    int fence_status;
    ama10_ocl_upload_failure_stage_t failure_stage;
    ama10_ocl_upload_state_t state;
    int host_safe;
    ama10_ocl_upload_ticket_t queued_ticket;
    ama10_ocl_upload_failure_record_t last_failure;
} ama10_ocl_upload_chunk_t;

int ama10_ocl_upload_chunk_init(ama10_ocl_upload_chunk_t *chunk, ama10_ocl_ctx_t *ctx,
                                size_t field_capacity, size_t byte_capacity);
int ama10_ocl_upload_chunk_set_identity(ama10_ocl_upload_chunk_t *chunk,
                                        uint64_t chunk_id, uint64_t record_id);
int ama10_ocl_upload_chunk_add(ama10_ocl_upload_chunk_t *chunk, ama10_cl_mem_t destination,
                               size_t destination_offset, size_t destination_capacity,
                               const void *source, size_t byte_count);
int ama10_ocl_upload_chunk_submit(ama10_ocl_upload_chunk_t *chunk,
                                  ama10_ocl_upload_ticket_t *out_ticket);
int ama10_ocl_upload_chunk_wait(ama10_ocl_upload_chunk_t *chunk,
                                const ama10_ocl_upload_ticket_t *ticket);
int ama10_ocl_upload_chunk_reset(ama10_ocl_upload_chunk_t *chunk);
/* Returns -2 and deliberately retains staging memory if a safe queue fence fails. */
int ama10_ocl_upload_chunk_destroy(ama10_ocl_upload_chunk_t *chunk);
/* Calls clFinish on this live context, then reclaims only owners matching its unique id and handles. */
int ama10_ocl_upload_quarantine_reap(ama10_ocl_ctx_t *ctx, size_t *out_reaped,
                                     int *out_finish_status);

/* Small real-device verification of offsets, deep-copy, event status, and generation reuse. */
int ama10_ocl_upload_chunk_self_test(ama10_ocl_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif

#include "ama10_tool_runtime.h"
#include "ama10_runtime.h"

#include <stdlib.h>
#include <string.h>

static const uint8_t ama10_tool_prefix[] = "{\"ama10_tool\":{";
static const uint8_t ama10_tool_error_result[] = "{\"ok\":false,\"error\":\"host_tool_failed\"}";

typedef struct {
    const uint8_t *source;
    size_t length;
    size_t position;
} ama10_tool_json_parser_t;

typedef struct {
    size_t start;
    size_t end;
} ama10_tool_json_span_t;

typedef struct {
    char name[AMA10_TOOL_NAME_CAP];
    size_t arguments_start;
    size_t arguments_len;
} ama10_tool_batch_item_t;

typedef struct {
    uint8_t *bytes;
    size_t capacity;
    size_t length;
} ama10_tool_json_writer_t;

static int ama10_tool_batch_callback(void *context,
                                     const uint8_t *arguments,
                                     size_t arguments_len,
                                     uint8_t *result,
                                     size_t result_capacity,
                                     size_t *result_len);

static int ama10_tool_name_char(uint8_t c, int first) {
    if ((c >= (uint8_t)'a' && c <= (uint8_t)'z') ||
        (c >= (uint8_t)'A' && c <= (uint8_t)'Z')) return 1;
    if (!first && ((c >= (uint8_t)'0' && c <= (uint8_t)'9') ||
                   c == (uint8_t)'_' || c == (uint8_t)'-' || c == (uint8_t)'.')) return 1;
    return 0;
}

static int ama10_tool_append_utf8(uint32_t cp, uint8_t *out, size_t cap, size_t *len) {
    uint8_t encoded[4];
    size_t n;
    if (cp <= UINT32_C(0x7f)) {
        encoded[0] = (uint8_t)cp; n = 1u;
    } else if (cp <= UINT32_C(0x7ff)) {
        encoded[0] = (uint8_t)(0xc0u | (cp >> 6));
        encoded[1] = (uint8_t)(0x80u | (cp & 0x3fu)); n = 2u;
    } else if (cp <= UINT32_C(0xffff)) {
        if (cp >= UINT32_C(0xd800) && cp <= UINT32_C(0xdfff)) return -1;
        encoded[0] = (uint8_t)(0xe0u | (cp >> 12));
        encoded[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
        encoded[2] = (uint8_t)(0x80u | (cp & 0x3fu)); n = 3u;
    } else if (cp <= UINT32_C(0x10ffff)) {
        encoded[0] = (uint8_t)(0xf0u | (cp >> 18));
        encoded[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3fu));
        encoded[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
        encoded[3] = (uint8_t)(0x80u | (cp & 0x3fu)); n = 4u;
    } else return -1;
    if (n > cap - *len) return -2;
    memcpy(out + *len, encoded, n);
    *len += n;
    return 0;
}

static int ama10_tool_hex4(const uint8_t *s, size_t n, size_t *pos, uint32_t *out_cp) {
    uint32_t value = 0;
    size_t i;
    if (n - *pos < 4u) return -1;
    for (i = 0; i < 4u; ++i) {
        uint8_t c = s[*pos + i];
        uint32_t digit;
        if (c >= (uint8_t)'0' && c <= (uint8_t)'9') digit = (uint32_t)(c - (uint8_t)'0');
        else if (c >= (uint8_t)'a' && c <= (uint8_t)'f') digit = (uint32_t)(c - (uint8_t)'a') + 10u;
        else if (c >= (uint8_t)'A' && c <= (uint8_t)'F') digit = (uint32_t)(c - (uint8_t)'A') + 10u;
        else return -1;
        value = (value << 4) | digit;
    }
    *pos += 4u;
    *out_cp = value;
    return 0;
}

static int ama10_tool_parse_string(const uint8_t *s, size_t n, size_t *pos,
                                   uint8_t *out, size_t cap, size_t *out_len) {
    size_t used = 0;
    if (*pos >= n || s[(*pos)++] != (uint8_t)'"') return -1;
    while (*pos < n) {
        uint8_t c = s[(*pos)++];
        if (c == (uint8_t)'"') {
            *out_len = used;
            return 0;
        }
        if (c < 0x20u) return -1;
        if (c == (uint8_t)'\\') {
            uint32_t cp;
            if (*pos >= n) return -1;
            c = s[(*pos)++];
            switch (c) {
                case (uint8_t)'"': cp = (uint32_t)'"'; break;
                case (uint8_t)'\\': cp = (uint32_t)'\\'; break;
                case (uint8_t)'/': cp = (uint32_t)'/'; break;
                case (uint8_t)'b': cp = 8u; break;
                case (uint8_t)'f': cp = 12u; break;
                case (uint8_t)'n': cp = 10u; break;
                case (uint8_t)'r': cp = 13u; break;
                case (uint8_t)'t': cp = 9u; break;
                case (uint8_t)'u':
                    if (ama10_tool_hex4(s, n, pos, &cp) != 0) return -1;
                    if (cp >= UINT32_C(0xd800) && cp <= UINT32_C(0xdbff)) {
                        uint32_t low;
                        if (n - *pos < 6u || s[*pos] != (uint8_t)'\\' || s[*pos + 1u] != (uint8_t)'u') return -1;
                        *pos += 2u;
                        if (ama10_tool_hex4(s, n, pos, &low) != 0 ||
                            low < UINT32_C(0xdc00) || low > UINT32_C(0xdfff)) return -1;
                        cp = UINT32_C(0x10000) + ((cp - UINT32_C(0xd800)) << 10) +
                             (low - UINT32_C(0xdc00));
                    } else if (cp >= UINT32_C(0xdc00) && cp <= UINT32_C(0xdfff)) return -1;
                    break;
                default: return -1;
            }
            {
                int rc = ama10_tool_append_utf8(cp, out, cap, &used);
                if (rc != 0) return rc;
            }
        } else {
            if (used >= cap) return -2;
            out[used++] = c;
        }
    }
    return -1;
}

static int ama10_tool_json_next_codepoint(const uint8_t *s, size_t n,
                                          size_t *pos, uint32_t *out_cp) {
    uint8_t c;
    uint32_t cp;
    unsigned need;
    uint32_t minimum;
    if (*pos >= n) return -1;
    c = s[(*pos)++];
    if (c == (uint8_t)'\\') {
        if (*pos >= n) return -1;
        c = s[(*pos)++];
        switch (c) {
            case (uint8_t)'"': cp = (uint32_t)'"'; break;
            case (uint8_t)'\\': cp = (uint32_t)'\\'; break;
            case (uint8_t)'/': cp = (uint32_t)'/'; break;
            case (uint8_t)'b': cp = 8u; break;
            case (uint8_t)'f': cp = 12u; break;
            case (uint8_t)'n': cp = 10u; break;
            case (uint8_t)'r': cp = 13u; break;
            case (uint8_t)'t': cp = 9u; break;
            case (uint8_t)'u': {
                if (ama10_tool_hex4(s, n, pos, &cp) != 0) return -1;
                if (cp >= UINT32_C(0xd800) && cp <= UINT32_C(0xdbff)) {
                    uint32_t low;
                    if (n - *pos < 6u || s[*pos] != (uint8_t)'\\' ||
                        s[*pos + 1u] != (uint8_t)'u') return -1;
                    *pos += 2u;
                    if (ama10_tool_hex4(s, n, pos, &low) != 0 ||
                        low < UINT32_C(0xdc00) || low > UINT32_C(0xdfff)) return -1;
                    cp = UINT32_C(0x10000) + ((cp - UINT32_C(0xd800)) << 10) +
                         (low - UINT32_C(0xdc00));
                } else if (cp >= UINT32_C(0xdc00) && cp <= UINT32_C(0xdfff)) return -1;
                break;
            }
            default: return -1;
        }
        *out_cp = cp;
        return 0;
    }
    if (c < 0x20u) return -1;
    if (c < 0x80u) {
        *out_cp = (uint32_t)c;
        return 0;
    }
    if (c >= 0xc2u && c <= 0xdfu) {
        cp = (uint32_t)(c & 0x1fu); need = 1u; minimum = 0x80u;
    } else if (c >= 0xe0u && c <= 0xefu) {
        cp = (uint32_t)(c & 0x0fu); need = 2u; minimum = 0x800u;
    } else if (c >= 0xf0u && c <= 0xf4u) {
        cp = (uint32_t)(c & 0x07u); need = 3u; minimum = 0x10000u;
    } else return -1;
    if ((size_t)need > n - *pos) return -1;
    while (need--) {
        uint8_t d = s[(*pos)++];
        if ((d & 0xc0u) != 0x80u) return -1;
        cp = (cp << 6) | (uint32_t)(d & 0x3fu);
    }
    if (cp < minimum || cp > 0x10ffffu ||
        (cp >= 0xd800u && cp <= 0xdfffu)) return -1;
    *out_cp = cp;
    return 0;
}

static int ama10_tool_json_parse_string(ama10_tool_json_parser_t *p,
                                        ama10_tool_json_span_t *span,
                                        uint8_t *decoded,
                                        size_t decoded_capacity,
                                        size_t *decoded_len) {
    size_t used = 0u;
    if (!p || p->position >= p->length || p->source[p->position] != (uint8_t)'"') return -1;
    p->position++;
    if (span) span->start = p->position;
    while (p->position < p->length) {
        uint32_t cp;
        if (p->source[p->position] == (uint8_t)'"') {
            if (span) span->end = p->position;
            p->position++;
            if (decoded_len) *decoded_len = used;
            return 0;
        }
        if (ama10_tool_json_next_codepoint(p->source, p->length,
                                           &p->position, &cp) != 0) return -1;
        if (decoded) {
            int rc = ama10_tool_append_utf8(cp, decoded, decoded_capacity, &used);
            if (rc != 0) return rc;
        }
    }
    return -1;
}

static int ama10_tool_json_span_equals_ascii(const uint8_t *source,
                                              ama10_tool_json_span_t span,
                                              const char *ascii) {
    size_t pos = span.start;
    size_t ascii_pos = 0u;
    while (pos < span.end) {
        uint32_t cp;
        if (ama10_tool_json_next_codepoint(source, span.end, &pos, &cp) != 0 ||
            cp != (uint32_t)(uint8_t)ascii[ascii_pos]) return 0;
        if (ascii[ascii_pos] == '\0') return 0;
        ascii_pos++;
    }
    return ascii[ascii_pos] == '\0';
}

static int ama10_tool_json_spans_equal(const uint8_t *source,
                                       ama10_tool_json_span_t a,
                                       ama10_tool_json_span_t b) {
    size_t apos = a.start, bpos = b.start;
    while (apos < a.end && bpos < b.end) {
        uint32_t acp, bcp;
        if (ama10_tool_json_next_codepoint(source, a.end, &apos, &acp) != 0 ||
            ama10_tool_json_next_codepoint(source, b.end, &bpos, &bcp) != 0 ||
            acp != bcp) return 0;
    }
    return apos == a.end && bpos == b.end;
}

static void ama10_tool_json_skip_ws(ama10_tool_json_parser_t *p) {
    while (p->position < p->length) {
        uint8_t c = p->source[p->position];
        if (c != (uint8_t)' ' && c != (uint8_t)'\t' &&
            c != (uint8_t)'\r' && c != (uint8_t)'\n') break;
        p->position++;
    }
}

static int ama10_tool_json_parse_value(ama10_tool_json_parser_t *p, unsigned depth);

static int ama10_tool_json_parse_object(ama10_tool_json_parser_t *p, unsigned depth) {
    ama10_tool_json_span_t keys[AMA10_TOOL_JSON_MAX_KEYS];
    size_t key_count = 0u;
    p->position++;
    ama10_tool_json_skip_ws(p);
    if (p->position < p->length && p->source[p->position] == (uint8_t)'}') {
        p->position++;
        return 0;
    }
    for (;;) {
        ama10_tool_json_span_t key;
        size_t i;
        int rc;
        if (p->position >= p->length || p->source[p->position] != (uint8_t)'"') return -1;
        rc = ama10_tool_json_parse_string(p, &key, NULL, 0u, NULL);
        if (rc != 0) return rc;
        if (key_count >= AMA10_TOOL_JSON_MAX_KEYS) return -2;
        for (i = 0u; i < key_count; ++i)
            if (ama10_tool_json_spans_equal(p->source, keys[i], key)) return -1;
        keys[key_count++] = key;
        ama10_tool_json_skip_ws(p);
        if (p->position >= p->length || p->source[p->position++] != (uint8_t)':') return -1;
        ama10_tool_json_skip_ws(p);
        rc = ama10_tool_json_parse_value(p, depth + 1u);
        if (rc != 0) return rc;
        ama10_tool_json_skip_ws(p);
        if (p->position >= p->length) return -1;
        if (p->source[p->position] == (uint8_t)'}') {
            p->position++;
            return 0;
        }
        if (p->source[p->position++] != (uint8_t)',') return -1;
        ama10_tool_json_skip_ws(p);
    }
}

static int ama10_tool_json_parse_array(ama10_tool_json_parser_t *p, unsigned depth) {
    p->position++;
    ama10_tool_json_skip_ws(p);
    if (p->position < p->length && p->source[p->position] == (uint8_t)']') {
        p->position++;
        return 0;
    }
    for (;;) {
        int rc = ama10_tool_json_parse_value(p, depth + 1u);
        if (rc != 0) return rc;
        ama10_tool_json_skip_ws(p);
        if (p->position >= p->length) return -1;
        if (p->source[p->position] == (uint8_t)']') {
            p->position++;
            return 0;
        }
        if (p->source[p->position++] != (uint8_t)',') return -1;
        ama10_tool_json_skip_ws(p);
    }
}

static int ama10_tool_json_parse_number(ama10_tool_json_parser_t *p) {
    size_t i = p->position;
    if (i < p->length && p->source[i] == (uint8_t)'-') i++;
    if (i >= p->length) return -1;
    if (p->source[i] == (uint8_t)'0') {
        i++;
        if (i < p->length && p->source[i] >= (uint8_t)'0' && p->source[i] <= (uint8_t)'9') return -1;
    } else {
        if (p->source[i] < (uint8_t)'1' || p->source[i] > (uint8_t)'9') return -1;
        do { i++; } while (i < p->length && p->source[i] >= (uint8_t)'0' && p->source[i] <= (uint8_t)'9');
    }
    if (i < p->length && p->source[i] == (uint8_t)'.') {
        i++;
        if (i >= p->length || p->source[i] < (uint8_t)'0' || p->source[i] > (uint8_t)'9') return -1;
        do { i++; } while (i < p->length && p->source[i] >= (uint8_t)'0' && p->source[i] <= (uint8_t)'9');
    }
    if (i < p->length && (p->source[i] == (uint8_t)'e' || p->source[i] == (uint8_t)'E')) {
        i++;
        if (i < p->length && (p->source[i] == (uint8_t)'+' || p->source[i] == (uint8_t)'-')) i++;
        if (i >= p->length || p->source[i] < (uint8_t)'0' || p->source[i] > (uint8_t)'9') return -1;
        do { i++; } while (i < p->length && p->source[i] >= (uint8_t)'0' && p->source[i] <= (uint8_t)'9');
    }
    p->position = i;
    return 0;
}

static int ama10_tool_json_match_literal(ama10_tool_json_parser_t *p, const char *literal) {
    size_t len = strlen(literal);
    if (len > p->length - p->position ||
        memcmp(p->source + p->position, literal, len) != 0) return 0;
    p->position += len;
    return 1;
}

static int ama10_tool_json_parse_value(ama10_tool_json_parser_t *p, unsigned depth) {
    int rc;
    if (depth > AMA10_TOOL_JSON_MAX_DEPTH) return -2;
    if (p->position >= p->length) return -1;
    switch (p->source[p->position]) {
        case (uint8_t)'"':
            return ama10_tool_json_parse_string(p, NULL, NULL, 0u, NULL);
        case (uint8_t)'{':
            return ama10_tool_json_parse_object(p, depth);
        case (uint8_t)'[':
            return ama10_tool_json_parse_array(p, depth);
        case (uint8_t)'t':
            return ama10_tool_json_match_literal(p, "true") ? 0 : -1;
        case (uint8_t)'f':
            return ama10_tool_json_match_literal(p, "false") ? 0 : -1;
        case (uint8_t)'n':
            return ama10_tool_json_match_literal(p, "null") ? 0 : -1;
        default:
            rc = ama10_tool_json_parse_number(p);
            return rc;
    }
}

static int ama10_tool_json_is_valid(const uint8_t *source, size_t length) {
    ama10_tool_json_parser_t p;
    if (!source || length == 0u) return 0;
    p.source = source;
    p.length = length;
    p.position = 0u;
    ama10_tool_json_skip_ws(&p);
    if (ama10_tool_json_parse_value(&p, 0u) != 0) return 0;
    ama10_tool_json_skip_ws(&p);
    return p.position == p.length;
}

static int ama10_tool_json_parse_batch(const uint8_t *source, size_t length,
                                       ama10_tool_batch_item_t *items,
                                       size_t item_capacity, size_t *item_count) {
    ama10_tool_json_parser_t p;
    size_t count = 0u;
    if (!source || !items || !item_count) return -1;
    p.source = source;
    p.length = length;
    p.position = 0u;
    ama10_tool_json_skip_ws(&p);
    if (p.position >= p.length || p.source[p.position++] != (uint8_t)'[') return -1;
    ama10_tool_json_skip_ws(&p);
    if (p.position < p.length && p.source[p.position] == (uint8_t)']') {
        p.position++;
        ama10_tool_json_skip_ws(&p);
        if (p.position != p.length) return -1;
        *item_count = 0u;
        return 0;
    }
    for (;;) {
        ama10_tool_batch_item_t item;
        int have_name = 0, have_arguments = 0;
        int rc;
        if (count >= item_capacity) return -2;
        memset(&item, 0, sizeof(item));
        ama10_tool_json_skip_ws(&p);
        if (p.position >= p.length || p.source[p.position++] != (uint8_t)'{') return -1;
        ama10_tool_json_skip_ws(&p);
        for (;;) {
            ama10_tool_json_span_t key;
            if (p.position >= p.length || p.source[p.position] != (uint8_t)'"') return -1;
            rc = ama10_tool_json_parse_string(&p, &key, NULL, 0u, NULL);
            if (rc != 0) return rc;
            ama10_tool_json_skip_ws(&p);
            if (p.position >= p.length || p.source[p.position++] != (uint8_t)':') return -1;
            ama10_tool_json_skip_ws(&p);
            if (ama10_tool_json_span_equals_ascii(source, key, "name")) {
                size_t name_len = 0u, i;
                if (have_name) return -1;
                rc = ama10_tool_json_parse_string(&p, NULL,
                    (uint8_t *)item.name, sizeof(item.name) - 1u, &name_len);
                if (rc != 0) return rc;
                if (name_len == 0u || name_len >= AMA10_TOOL_NAME_CAP) return -1;
                for (i = 0u; i < name_len; ++i)
                    if (!ama10_tool_name_char((uint8_t)item.name[i], i == 0u)) return -1;
                item.name[name_len] = '\0';
                have_name = 1;
            } else if (ama10_tool_json_span_equals_ascii(source, key, "arguments")) {
                if (have_arguments) return -1;
                item.arguments_start = p.position;
                rc = ama10_tool_json_parse_value(&p, 1u);
                if (rc != 0) return rc;
                item.arguments_len = p.position - item.arguments_start;
                have_arguments = 1;
            } else return -1;
            ama10_tool_json_skip_ws(&p);
            if (p.position >= p.length) return -1;
            if (p.source[p.position] == (uint8_t)'}') {
                p.position++;
                break;
            }
            if (p.source[p.position++] != (uint8_t)',') return -1;
            ama10_tool_json_skip_ws(&p);
        }
        if (!have_name || !have_arguments) return -1;
        items[count++] = item;
        ama10_tool_json_skip_ws(&p);
        if (p.position >= p.length) return -1;
        if (p.source[p.position] == (uint8_t)']') {
            p.position++;
            ama10_tool_json_skip_ws(&p);
            if (p.position != p.length) return -1;
            *item_count = count;
            return 0;
        }
        if (p.source[p.position++] != (uint8_t)',') return -1;
        ama10_tool_json_skip_ws(&p);
    }
}

void ama10_tool_dispatcher_init(ama10_tool_dispatcher_t *dispatcher) {
    if (!dispatcher) return;
    memset(dispatcher, 0, sizeof(*dispatcher));
    memcpy(dispatcher->entries[0].name, "batch", sizeof("batch"));
    dispatcher->entries[0].callback = ama10_tool_batch_callback;
    dispatcher->entries[0].context = dispatcher;
    dispatcher->count = 1u;
}

int ama10_tool_dispatcher_register(ama10_tool_dispatcher_t *dispatcher,
                                   const char *name,
                                   ama10_tool_callback_fn callback,
                                   void *context) {
    size_t len, i;
    if (!dispatcher || !name || !callback) return AMA10_TOOL_ERR_ARGUMENT;
    len = strlen(name);
    if (len == 0u || len >= AMA10_TOOL_NAME_CAP) return AMA10_TOOL_ERR_ARGUMENT;
    if (strcmp(name, "batch") == 0) return AMA10_TOOL_ERR_DUPLICATE;
    for (i = 0; i < len; ++i) {
        if (!ama10_tool_name_char((uint8_t)name[i], i == 0u)) return AMA10_TOOL_ERR_ARGUMENT;
    }
    for (i = 0; i < dispatcher->count; ++i) {
        if (strcmp(dispatcher->entries[i].name, name) == 0) return AMA10_TOOL_ERR_DUPLICATE;
    }
    if (dispatcher->count >= AMA10_TOOL_MAX_TOOLS) return AMA10_TOOL_ERR_CAPACITY;
    memcpy(dispatcher->entries[dispatcher->count].name, name, len + 1u);
    dispatcher->entries[dispatcher->count].callback = callback;
    dispatcher->entries[dispatcher->count].context = context;
    ++dispatcher->count;
    return AMA10_TOOL_OK;
}

int ama10_tool_parse_call(const uint8_t *content,
                          size_t content_len,
                          char *name_out,
                          size_t name_capacity,
                          size_t *name_len_out,
                          uint8_t *arguments_out,
                          size_t arguments_capacity,
                          size_t *arguments_len_out) {
    static const uint8_t name_key[] = "\"name\":";
    static const uint8_t args_key[] = ",\"arguments\":";
    size_t pos = 0, name_len = 0, args_len = 0, i;
    if (!content || !name_out || name_capacity == 0u || !name_len_out ||
        !arguments_out || !arguments_len_out) return AMA10_TOOL_ERR_ARGUMENT;
    if (content_len < sizeof(ama10_tool_prefix) - 1u ||
        memcmp(content, ama10_tool_prefix, sizeof(ama10_tool_prefix) - 1u) != 0)
        return AMA10_TOOL_NOT_CALL;
    pos = sizeof(ama10_tool_prefix) - 1u;
    if (content_len - pos < sizeof(name_key) - 1u ||
        memcmp(content + pos, name_key, sizeof(name_key) - 1u) != 0)
        return AMA10_TOOL_ERR_MALFORMED;
    pos += sizeof(name_key) - 1u;
    {
        int string_rc = ama10_tool_parse_string(content, content_len, &pos,
                                                (uint8_t *)name_out,
                                                name_capacity - 1u, &name_len);
        if (string_rc == -2) return AMA10_TOOL_ERR_CAPACITY;
        if (string_rc != 0 || name_len == 0u || name_len >= AMA10_TOOL_NAME_CAP)
            return AMA10_TOOL_ERR_MALFORMED;
    }
    for (i = 0; i < name_len; ++i) {
        if (!ama10_tool_name_char((uint8_t)name_out[i], i == 0u)) return AMA10_TOOL_ERR_MALFORMED;
    }
    name_out[name_len] = '\0';
    if (content_len - pos < sizeof(args_key) - 1u ||
        memcmp(content + pos, args_key, sizeof(args_key) - 1u) != 0)
        return AMA10_TOOL_ERR_MALFORMED;
    pos += sizeof(args_key) - 1u;
    {
        int string_rc = ama10_tool_parse_string(content, content_len, &pos,
                                                arguments_out, arguments_capacity, &args_len);
        if (string_rc == -2) return AMA10_TOOL_ERR_CAPACITY;
        if (string_rc != 0) return AMA10_TOOL_ERR_MALFORMED;
    }
    if (content_len - pos != 2u || content[pos] != (uint8_t)'}' || content[pos + 1u] != (uint8_t)'}')
        return AMA10_TOOL_ERR_MALFORMED;
    *name_len_out = name_len;
    *arguments_len_out = args_len;
    return AMA10_TOOL_OK;
}

static const ama10_tool_entry_t *ama10_tool_find(const ama10_tool_dispatcher_t *d,
                                                  const char *name) {
    size_t i;
    if (!d || !name) return NULL;
    for (i = 0; i < d->count; ++i)
        if (strcmp(d->entries[i].name, name) == 0) return &d->entries[i];
    return NULL;
}

static int ama10_tool_json_write(ama10_tool_json_writer_t *w,
                                 const uint8_t *bytes, size_t length) {
    if (!w || (length > 0u && !bytes) || length > w->capacity - w->length) return 0;
    if (length > 0u) memcpy(w->bytes + w->length, bytes, length);
    w->length += length;
    return 1;
}

static int ama10_tool_json_write_literal(ama10_tool_json_writer_t *w,
                                         const char *literal) {
    return ama10_tool_json_write(w, (const uint8_t *)literal, strlen(literal));
}

static int ama10_tool_utf8_valid(const uint8_t *s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        uint8_t c = s[i++];
        uint32_t cp;
        unsigned need;
        uint32_t minimum;
        if (c < 0x80u) continue;
        if (c >= 0xc2u && c <= 0xdfu) { cp = (uint32_t)(c & 0x1fu); need = 1u; minimum = 0x80u; }
        else if (c >= 0xe0u && c <= 0xefu) { cp = (uint32_t)(c & 0x0fu); need = 2u; minimum = 0x800u; }
        else if (c >= 0xf0u && c <= 0xf4u) { cp = (uint32_t)(c & 0x07u); need = 3u; minimum = 0x10000u; }
        else return 0;
        if ((size_t)need > n - i) return 0;
        while (need--) {
            uint8_t d = s[i++];
            if ((d & 0xc0u) != 0x80u) return 0;
            cp = (cp << 6) | (uint32_t)(d & 0x3fu);
        }
        if (cp < minimum || cp > 0x10ffffu ||
            (cp >= 0xd800u && cp <= 0xdfffu)) return 0;
    }
    return 1;
}

static int ama10_tool_json_write_string(ama10_tool_json_writer_t *w,
                                        const uint8_t *bytes, size_t length) {
    static const char hex[] = "0123456789abcdef";
    size_t i;
    int valid_utf8 = ama10_tool_utf8_valid(bytes, length);
    if (!ama10_tool_json_write_literal(w, "\"")) return 0;
    for (i = 0u; i < length; ++i) {
        uint8_t c = bytes[i];
        const char *escape = NULL;
        switch (c) {
            case (uint8_t)'"': escape = "\\\""; break;
            case (uint8_t)'\\': escape = "\\\\"; break;
            case 8u: escape = "\\b"; break;
            case 12u: escape = "\\f"; break;
            case 10u: escape = "\\n"; break;
            case 13u: escape = "\\r"; break;
            case 9u: escape = "\\t"; break;
            default: break;
        }
        if (escape) {
            if (!ama10_tool_json_write_literal(w, escape)) return 0;
        } else if (c < 0x20u || (c >= 0x80u && !valid_utf8)) {
            uint8_t encoded[6];
            encoded[0] = (uint8_t)'\\'; encoded[1] = (uint8_t)'u';
            encoded[2] = (uint8_t)'0'; encoded[3] = (uint8_t)'0';
            encoded[4] = (uint8_t)hex[c >> 4]; encoded[5] = (uint8_t)hex[c & 0x0fu];
            if (!ama10_tool_json_write(w, encoded, sizeof(encoded))) return 0;
        } else if (!ama10_tool_json_write(w, &c, 1u)) return 0;
    }
    return ama10_tool_json_write_literal(w, "\"");
}

static int ama10_tool_batch_append_error(ama10_tool_json_writer_t *w,
                                         const ama10_tool_batch_item_t *item,
                                         const char *error) {
    return ama10_tool_json_write_literal(w, "{\"name\":") &&
           ama10_tool_json_write_string(w, (const uint8_t *)item->name, strlen(item->name)) &&
           ama10_tool_json_write_literal(w, ",\"ok\":false,\"error\":") &&
           ama10_tool_json_write_string(w, (const uint8_t *)error, strlen(error)) &&
           ama10_tool_json_write_literal(w, "}");
}

static int ama10_tool_batch_callback(void *context,
                                     const uint8_t *arguments,
                                     size_t arguments_len,
                                     uint8_t *result,
                                     size_t result_capacity,
                                     size_t *result_len) {
    ama10_tool_dispatcher_t *dispatcher = (ama10_tool_dispatcher_t *)context;
    ama10_tool_batch_item_t items[AMA10_TOOL_BATCH_MAX_ITEMS];
    ama10_tool_json_writer_t writer;
    uint8_t *child_result;
    size_t item_count = 0u, i;
    int parse_rc;
    if (!dispatcher || !arguments || !result || !result_len) return -1;
    *result_len = 0u;
    parse_rc = ama10_tool_json_parse_batch(arguments, arguments_len,
                                           items, AMA10_TOOL_BATCH_MAX_ITEMS,
                                           &item_count);
    if (parse_rc != 0) return -1;
    child_result = (uint8_t *)malloc(result_capacity > 0u ? result_capacity : 1u);
    if (!child_result) return -1;
    writer.bytes = result;
    writer.capacity = result_capacity;
    writer.length = 0u;
    if (!ama10_tool_json_write_literal(&writer, "[")) {
        free(child_result);
        return -1;
    }
    for (i = 0u; i < item_count; ++i) {
        const ama10_tool_entry_t *entry;
        size_t child_len = 0u;
        int child_rc;
        if (i > 0u && !ama10_tool_json_write_literal(&writer, ",")) {
            free(child_result);
            return -1;
        }
        if (strcmp(items[i].name, "batch") == 0) {
            if (!ama10_tool_batch_append_error(&writer, &items[i], "recursive_batch_disallowed")) {
                free(child_result);
                return -1;
            }
            continue;
        }
        entry = ama10_tool_find(dispatcher, items[i].name);
        if (!entry) {
            if (!ama10_tool_batch_append_error(&writer, &items[i], "unknown_tool")) {
                free(child_result);
                return -1;
            }
            continue;
        }
        child_rc = entry->callback(entry->context,
                                   arguments + items[i].arguments_start,
                                   items[i].arguments_len,
                                   child_result, result_capacity, &child_len);
        if (child_rc != 0 || child_len > result_capacity) {
            if (!ama10_tool_batch_append_error(&writer, &items[i], "tool_execution_failed")) {
                free(child_result);
                return -1;
            }
            continue;
        }
        if (!ama10_tool_json_write_literal(&writer, "{\"name\":") ||
            !ama10_tool_json_write_string(&writer, (const uint8_t *)items[i].name,
                                          strlen(items[i].name)) ||
            !ama10_tool_json_write_literal(&writer, ",\"ok\":true,\"result\":")) {
            free(child_result);
            return -1;
        }
        if (ama10_tool_json_is_valid(child_result, child_len)) {
            if (!ama10_tool_json_write(&writer, child_result, child_len)) {
                free(child_result);
                return -1;
            }
        } else if (!ama10_tool_json_write_string(&writer, child_result, child_len)) {
            free(child_result);
            return -1;
        }
        if (!ama10_tool_json_write_literal(&writer, "}")) {
            free(child_result);
            return -1;
        }
    }
    if (!ama10_tool_json_write_literal(&writer, "]")) {
        free(child_result);
        return -1;
    }
    free(child_result);
    *result_len = writer.length;
    return 0;
}

static int ama10_tool_feed(ama10_tool_feed_message_fn feed, void *context,
                           uint16_t role, const uint8_t *content, size_t len) {
    if (len > (size_t)INT32_MAX) return AMA10_TOOL_ERR_CAPACITY;
    return feed(context, role, content, len) == 0 ? AMA10_TOOL_OK : AMA10_TOOL_ERR_FEED;
}

int ama10_tool_route_response(ama10_tool_dispatcher_t *dispatcher,
                              const uint8_t *assistant_content,
                              size_t assistant_content_len,
                              uint8_t *argument_scratch,
                              size_t argument_capacity,
                              uint8_t *result_out,
                              size_t result_capacity,
                              size_t *result_len_out,
                              ama10_tool_feed_message_fn feed_message,
                              void *feed_context) {
    char name[AMA10_TOOL_NAME_CAP];
    size_t name_len = 0, arguments_len = 0, result_len = 0;
    int rc, callback_rc = -1;
    const ama10_tool_entry_t *entry;
    if (!dispatcher || !assistant_content || !argument_scratch || !result_out ||
        !result_len_out || !feed_message) return AMA10_TOOL_ERR_ARGUMENT;
    *result_len_out = 0u;
    rc = ama10_tool_parse_call(assistant_content, assistant_content_len,
                               name, sizeof(name), &name_len,
                               argument_scratch, argument_capacity, &arguments_len);
    (void)name_len;
    if (rc != AMA10_TOOL_OK) return rc;
    rc = ama10_tool_feed(feed_message, feed_context, AMA10_PROTO_ROLE_TOOL_C,
                         assistant_content, assistant_content_len);
    if (rc != AMA10_TOOL_OK) return rc;
    entry = ama10_tool_find(dispatcher, name);
    if (entry && result_capacity > 0u)
        callback_rc = entry->callback(entry->context, argument_scratch, arguments_len,
                                      result_out, result_capacity, &result_len);
    if (!entry || callback_rc != 0 || result_len > result_capacity) {
        if (sizeof(ama10_tool_error_result) - 1u > result_capacity)
            return AMA10_TOOL_ERR_CAPACITY;
        memcpy(result_out, ama10_tool_error_result, sizeof(ama10_tool_error_result) - 1u);
        result_len = sizeof(ama10_tool_error_result) - 1u;
        rc = AMA10_TOOL_ROUTED_WITH_ERROR;
    } else rc = AMA10_TOOL_OK;
    if (ama10_tool_feed(feed_message, feed_context, AMA10_PROTO_ROLE_TOOL_R,
                         result_out, result_len) != AMA10_TOOL_OK)
        return AMA10_TOOL_ERR_FEED;
    *result_len_out = result_len;
    return rc;
}

typedef struct {
    uint16_t roles[4];
    uint8_t bodies[4][512];
    size_t lengths[4];
    size_t count;
} ama10_tool_test_history_t;

static int ama10_tool_test_callback(void *context, const uint8_t *arguments,
                                    size_t arguments_len, uint8_t *result,
                                    size_t result_capacity, size_t *result_len) {
    static const uint8_t prefix[] = "got:";
    size_t i;
    if (context) (*(size_t *)context)++;
    if (!arguments || !result || !result_len || result_capacity < sizeof(prefix) - 1u + arguments_len)
        return -1;
    memcpy(result, prefix, sizeof(prefix) - 1u);
    for (i = 0; i < arguments_len; ++i) result[sizeof(prefix) - 1u + i] = arguments[i];
    *result_len = sizeof(prefix) - 1u + arguments_len;
    return 0;
}

static int ama10_tool_test_json_callback(void *context, const uint8_t *arguments,
                                        size_t arguments_len, uint8_t *result,
                                        size_t result_capacity, size_t *result_len) {
    if (context) (*(size_t *)context)++;
    if (!arguments || !result || !result_len || arguments_len > result_capacity) return -1;
    if (arguments_len > 0u) memcpy(result, arguments, arguments_len);
    *result_len = arguments_len;
    return 0;
}

static int ama10_tool_test_feed(void *context, uint16_t role,
                                const uint8_t *content, size_t len) {
    ama10_tool_test_history_t *history = (ama10_tool_test_history_t *)context;
    if (!history || history->count >= 4u || len > sizeof(history->bodies[0])) return -1;
    history->roles[history->count] = role;
    if (len > 0u) memcpy(history->bodies[history->count], content, len);
    history->lengths[history->count] = len;
    ++history->count;
    return 0;
}

int ama10_tool_runtime_self_test(void) {
    static const uint8_t call[] = "{\"ama10_tool\":{\"name\":\"echo\",\"arguments\":\"{\\\"x\\\":1,\\\"text\\\":\\\"hi\\\"}\"}}";
    static const uint8_t batch_call[] =
        "{\"ama10_tool\":{\"name\":\"batch\",\"arguments\":\"[{\\\"name\\\":\\\"raw\\\",\\\"arguments\\\":{\\\"x\\\":1,\\\"nested\\\":[1,{\\\"q\\\":\\\"a,b\\\"}]}},{\\\"name\\\":\\\"missing\\\",\\\"arguments\\\":{\\\"x\\\":2}},{\\\"name\\\":\\\"echo\\\",\\\"arguments\\\":[\\\"x\\\",{\\\"y\\\":true}]}]\"}}";
    static const uint8_t batch_duplicate[] =
        "{\"ama10_tool\":{\"name\":\"batch\",\"arguments\":\"[{\\\"name\\\":\\\"echo\\\",\\\"name\\\":\\\"echo\\\",\\\"arguments\\\":{}}]\"}}";
    static const uint8_t batch_nested_duplicate[] =
        "{\"ama10_tool\":{\"name\":\"batch\",\"arguments\":\"[{\\\"name\\\":\\\"echo\\\",\\\"arguments\\\":{\\\"x\\\":1,\\\"x\\\":2}}]\"}}";
    static const uint8_t batch_escaped_duplicate[] =
        "{\"ama10_tool\":{\"name\":\"batch\",\"arguments\":\"[{\\\"name\\\":\\\"echo\\\",\\\"arguments\\\":{\\\"x\\\":1,\\\"\\\\u0078\\\":2}}]\"}}";
    static const uint8_t ordinary[] = "I can answer directly.";
    static const uint8_t bad[] = "{\"ama10_tool\":{\"name\":\"echo\",\"arguments\":\"broken\"}";
    static const uint8_t expected[] = "got:{\"x\":1,\"text\":\"hi\"}";
    static const uint8_t batch_expected[] =
        "[{\"name\":\"raw\",\"ok\":true,\"result\":{\"x\":1,\"nested\":[1,{\"q\":\"a,b\"}]}},{\"name\":\"missing\",\"ok\":false,\"error\":\"unknown_tool\"},{\"name\":\"echo\",\"ok\":true,\"result\":\"got:[\\\"x\\\",{\\\"y\\\":true}]\"}]";
    ama10_tool_dispatcher_t dispatcher;
    ama10_tool_test_history_t history;
    uint8_t arguments[512], result[512];
    size_t result_len = 0, name_len = 0, args_len = 0;
    size_t callback_calls = 0u;
    char name[AMA10_TOOL_NAME_CAP];
    int rc;
    memset(&history, 0, sizeof(history));
    ama10_tool_dispatcher_init(&dispatcher);
    if (ama10_tool_dispatcher_register(&dispatcher, "batch", ama10_tool_test_callback, NULL) != AMA10_TOOL_ERR_DUPLICATE ||
        ama10_tool_dispatcher_register(&dispatcher, "echo", ama10_tool_test_callback, &callback_calls) != AMA10_TOOL_OK ||
        ama10_tool_dispatcher_register(&dispatcher, "raw", ama10_tool_test_json_callback, &callback_calls) != AMA10_TOOL_OK ||
        ama10_tool_dispatcher_register(&dispatcher, "echo", ama10_tool_test_callback, NULL) != AMA10_TOOL_ERR_DUPLICATE)
        return -1;
    if (ama10_tool_parse_call(call, sizeof(call) - 1u, name, sizeof(name), &name_len,
                              arguments, sizeof(arguments), &args_len) != AMA10_TOOL_OK ||
        name_len != 4u || strcmp(name, "echo") != 0 || args_len != 19u)
        return -2;
    rc = ama10_tool_route_response(&dispatcher, ordinary, sizeof(ordinary) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_NOT_CALL || history.count != 0u) return -3;
    rc = ama10_tool_route_response(&dispatcher, bad, sizeof(bad) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_ERR_MALFORMED || history.count != 0u) return -4;
    rc = ama10_tool_route_response(&dispatcher, call, sizeof(call) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_OK || result_len != sizeof(expected) - 1u ||
        memcmp(result, expected, result_len) != 0 || history.count != 2u ||
        callback_calls != 1u ||
        history.roles[0] != AMA10_PROTO_ROLE_TOOL_C || history.roles[1] != AMA10_PROTO_ROLE_TOOL_R ||
        history.lengths[0] != sizeof(call) - 1u ||
        memcmp(history.bodies[0], call, sizeof(call) - 1u) != 0 ||
        history.lengths[1] != result_len || memcmp(history.bodies[1], expected, result_len) != 0)
        return -5;
    callback_calls = 0u;
    history.count = 0u;
    rc = ama10_tool_route_response(&dispatcher, batch_call, sizeof(batch_call) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_OK || result_len != sizeof(batch_expected) - 1u ||
        memcmp(result, batch_expected, result_len) != 0 || callback_calls != 2u ||
        history.count != 2u || history.roles[0] != AMA10_PROTO_ROLE_TOOL_C ||
        history.roles[1] != AMA10_PROTO_ROLE_TOOL_R) return -6;
    {
        size_t short_len = 0u;
        char short_name[AMA10_TOOL_NAME_CAP];
        if (ama10_tool_parse_call(batch_call, sizeof(batch_call) - 1u,
                                  short_name, sizeof(short_name), &name_len,
                                  arguments, 8u, &short_len) != AMA10_TOOL_ERR_CAPACITY)
            return -7;
    }
    callback_calls = 0u;
    history.count = 0u;
    rc = ama10_tool_route_response(&dispatcher, batch_duplicate, sizeof(batch_duplicate) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_ROUTED_WITH_ERROR || callback_calls != 0u) return -8;
    history.count = 0u;
    rc = ama10_tool_route_response(&dispatcher, batch_nested_duplicate,
                                   sizeof(batch_nested_duplicate) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_ROUTED_WITH_ERROR || callback_calls != 0u) return -9;
    history.count = 0u;
    rc = ama10_tool_route_response(&dispatcher, batch_escaped_duplicate,
                                   sizeof(batch_escaped_duplicate) - 1u,
                                   arguments, sizeof(arguments), result, sizeof(result), &result_len,
                                   ama10_tool_test_feed, &history);
    if (rc != AMA10_TOOL_ROUTED_WITH_ERROR || callback_calls != 0u) return -10;
    return 0;
}

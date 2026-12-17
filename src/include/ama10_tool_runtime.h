#ifndef AMA10_TOOL_RUNTIME_H
#define AMA10_TOOL_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_TOOL_MAX_TOOLS 32u
#define AMA10_TOOL_NAME_CAP 64u
#define AMA10_TOOL_BATCH_MAX_ITEMS 64u
#define AMA10_TOOL_JSON_MAX_DEPTH 32u
#define AMA10_TOOL_JSON_MAX_KEYS 128u

typedef int (*ama10_tool_callback_fn)(void *context,
                                      const uint8_t *arguments,
                                      size_t arguments_len,
                                      uint8_t *result,
                                      size_t result_capacity,
                                      size_t *result_len);

typedef int (*ama10_tool_feed_message_fn)(void *context,
                                          uint16_t role_token_id,
                                          const uint8_t *content,
                                          size_t content_len);

typedef struct {
    char name[AMA10_TOOL_NAME_CAP];
    ama10_tool_callback_fn callback;
    void *context;
} ama10_tool_entry_t;

typedef struct {
    ama10_tool_entry_t entries[AMA10_TOOL_MAX_TOOLS];
    size_t count;
} ama10_tool_dispatcher_t;

typedef struct {
    char name[AMA10_TOOL_NAME_CAP];
    size_t name_len;
    const uint8_t *arguments;
    size_t arguments_len;
} ama10_tool_call_t;

enum {
    AMA10_TOOL_OK = 0,
    AMA10_TOOL_NOT_CALL = 1,
    AMA10_TOOL_ROUTED_WITH_ERROR = 2,
    AMA10_TOOL_ERR_ARGUMENT = -1,
    AMA10_TOOL_ERR_MALFORMED = -2,
    AMA10_TOOL_ERR_CAPACITY = -3,
    AMA10_TOOL_ERR_DUPLICATE = -4,
    AMA10_TOOL_ERR_UNKNOWN = -5,
    AMA10_TOOL_ERR_CALLBACK = -6,
    AMA10_TOOL_ERR_FEED = -7
};

/* Initializes a registry with the reserved built-in "batch" dispatcher. */
void ama10_tool_dispatcher_init(ama10_tool_dispatcher_t *dispatcher);

/* Registers an explicit host callback; "batch" is reserved and cannot be replaced. */
int ama10_tool_dispatcher_register(ama10_tool_dispatcher_t *dispatcher,
                                   const char *name,
                                   ama10_tool_callback_fn callback,
                                   void *context);

/*
 * Parses only the complete envelope
 * {"ama10_tool":{"name":"NAME","arguments":"TEXT"}}.
 * Escaped JSON strings are decoded into caller-owned storage. Ordinary assistant
 * text returns AMA10_TOOL_NOT_CALL; malformed envelopes return a negative code.
 */
int ama10_tool_parse_call(const uint8_t *content,
                          size_t content_len,
                          char *name_out,
                          size_t name_capacity,
                          size_t *name_len_out,
                          uint8_t *arguments_out,
                          size_t arguments_capacity,
                          size_t *arguments_len_out);

/*
 * Routes one complete assistant response. A valid call is appended with role
 * TOOL_C, invoked through its registered callback, and its result (or a generic
 * host error result) is appended with role TOOL_R. The reserved "batch" callback
 * accepts a JSON array of {"name":string,"arguments":any-json-value} entries,
 * validates the complete batch before invoking children, and returns a JSON
 * array of per-entry results. Normal assistant text returns AMA10_TOOL_NOT_CALL.
 * Caller retains control of the next assistant generation.
 */
int ama10_tool_route_response(ama10_tool_dispatcher_t *dispatcher,
                              const uint8_t *assistant_content,
                              size_t assistant_content_len,
                              uint8_t *argument_scratch,
                              size_t argument_capacity,
                              uint8_t *result_out,
                              size_t result_capacity,
                              size_t *result_len_out,
                              ama10_tool_feed_message_fn feed_message,
                              void *feed_context);

/* Local parser/registry/router test using an in-memory callback and history sink. */
int ama10_tool_runtime_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_TOOL_RUNTIME_H */

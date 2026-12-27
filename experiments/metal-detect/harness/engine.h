// What an engine has to offer. Rows may come in any order, but row k is the same box in all three outputs.
#pragma once
enum { SIDE = 576, ROWS = 300 };

// `onnx` is the released detector. An engine may keep prepared files in the folder $DETECT_CACHE.
// Null if it fails.
void *detect_open(const char *onnx);
// `photo`: 3 x SIDE x SIDE, normalised. `boxes`: ROWS x 4, `logits`: ROWS x 4, `directions`: ROWS x 2.
// Returns 0 if all is well, and only when the answers are complete.
int detect_predict(void *engine, const float *photo, float *boxes, float *logits, float *directions);
// The same for `n` photos, one after another in memory. Each gets the answer that `detect_predict` gives, to the bit.
int detect_predict_many(void *engine, int n, const float *photos, float *boxes, float *logits, float *directions);
void detect_close(void *engine);

// The engine to beat: beaker's Core ML model on the GPU. $DETECT_COREML is the compiled model.
#import <CoreML/CoreML.h>
#include "engine.h"

void *detect_open(const char *onnx) {
    @autoreleasepool {
        MLModelConfiguration *configuration = [MLModelConfiguration new];
        configuration.computeUnits = MLComputeUnitsCPUAndGPU;
        NSURL *url = [NSURL fileURLWithPath:@(getenv("DETECT_COREML"))];
        NSError *error = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&error];
        if (!model) NSLog(@"%@", error);
        return (void *)CFBridgingRetain(model);
    }
}

static int copy(id<MLFeatureProvider> answer, NSString *name, int columns, float *to) {
    MLMultiArray *from = [answer featureValueForName:name].multiArrayValue;
    if (from.count != ROWS * columns) return 1;
    long row = from.strides[1].longValue, column = from.strides[2].longValue;
    __block int bad = 0;
    [from getBytesWithHandler:^(const void *bytes, NSInteger size) {
        for (int k = 0; k < ROWS; k++)
            for (int c = 0; c < columns; c++) {
                long at = k * row + c * column;
                if (from.dataType == MLMultiArrayDataTypeFloat32) to[k * columns + c] = ((const float *)bytes)[at];
                else if (from.dataType == MLMultiArrayDataTypeFloat16) to[k * columns + c] = ((const _Float16 *)bytes)[at];
                else bad = 1;
            }
    }];
    return bad;
}

int detect_predict(void *engine, const float *photo, float *boxes, float *logits, float *directions) {
    @autoreleasepool {
        MLModel *model = (__bridge MLModel *)engine;
        NSError *error = nil;
        MLMultiArray *image = [[MLMultiArray alloc] initWithDataPointer:(void *)photo shape:@[@1, @3, @(SIDE), @(SIDE)]
            dataType:MLMultiArrayDataTypeFloat32 strides:@[@(3 * SIDE * SIDE), @(SIDE * SIDE), @(SIDE), @1]
            deallocator:nil error:&error];
        id input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"photo": image} error:&error];
        id<MLFeatureProvider> answer = [model predictionFromFeatures:input error:&error];
        if (!answer) { NSLog(@"%@", error); return 1; }
        return copy(answer, @"boxes", 4, boxes) || copy(answer, @"logits", 4, logits) || copy(answer, @"directions", 2, directions);
    }
}

int detect_predict_many(void *engine, int n, const float *photos, float *boxes, float *logits, float *directions) {
    for (int k = 0; k < n; k++)
        if (detect_predict(engine, photos + (size_t)k * 3 * SIDE * SIDE, boxes + k * ROWS * 4, logits + k * ROWS * 4, directions + k * ROWS * 2)) return 1;
    return 0;
}

void detect_close(void *engine) { if (engine) CFRelease(engine); }

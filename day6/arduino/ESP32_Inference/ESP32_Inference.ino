// ESP32-S3 Arduino IDE: inference on the MCU,
// input pixels over USB serial.

#include <Arduino.h>
#include "esp_heap_caps.h"
#include <Chirale_TensorFlowLite.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <math.h>

#if !__has_include("model_data.h")
#error "Run train_model.py or embed_model.py to generate model_data.h first."
#endif

#include "model_data.h"

// =====================================================
// Memory configuration
// =====================================================

constexpr size_t kMaxPixels = 64 * 64;

#ifndef TENSOR_ARENA_KB
#define TENSOR_ARENA_KB 96
#endif

constexpr size_t kArenaBytes = TENSOR_ARENA_KB * 1024;

static size_t kPixels = 0;

// Dynamically allocated tensor arena
static uint8_t* arena = nullptr;

static uint8_t pixels[kMaxPixels];

static tflite::MicroInterpreter* interpreter = nullptr;

static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

static bool ready = false;

// =====================================================
// Memory information
// =====================================================

static void printMemoryInfo() {
    Serial.println("========== MEMORY INFORMATION ==========");

    Serial.printf("Total heap: %u bytes\n",
                  ESP.getHeapSize());

    Serial.printf("Free heap: %u bytes\n",
                  ESP.getFreeHeap());

    Serial.printf("Total PSRAM: %u bytes\n",
                  ESP.getPsramSize());

    Serial.printf("Free PSRAM: %u bytes\n",
                  ESP.getFreePsram());

    Serial.printf("Largest internal free block: %u bytes\n",
                  (unsigned)heap_caps_get_largest_free_block(
                      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT
                  ));

    Serial.printf("Requested tensor arena: %u bytes\n",
                  (unsigned)kArenaBytes);

    Serial.println("========================================");
}

// =====================================================
// Dynamic tensor arena allocation
// =====================================================

static bool allocateTensorArena() {

    // First preference: external PSRAM
    if (psramFound()) {

        Serial.println("PSRAM detected.");

        arena = static_cast<uint8_t*>(
            heap_caps_aligned_alloc(
                16,
                kArenaBytes,
                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
            )
        );

        if (arena != nullptr) {
            Serial.println("Tensor arena allocated in PSRAM.");
        }
    }
    else {
        Serial.println("PSRAM not detected.");
    }

    // Fallback: internal RAM
    if (arena == nullptr) {

        Serial.println("Trying internal RAM allocation...");

        arena = static_cast<uint8_t*>(
            heap_caps_aligned_alloc(
                16,
                kArenaBytes,
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT
            )
        );

        if (arena != nullptr) {
            Serial.println("Tensor arena allocated in internal RAM.");
        }
    }

    // Allocation failure
    if (arena == nullptr) {
        Serial.println("ERROR Tensor arena allocation failed");
        return false;
    }

    memset(arena, 0, kArenaBytes);

    Serial.printf("Allocated tensor arena: %u bytes\n",
                  (unsigned)kArenaBytes);

    return true;
}

// =====================================================
// Announce readiness to Python host
// =====================================================

static void announce() {

    Serial.printf(
        "READY %s %u\n",
        g_model_sha256,
        (unsigned)interpreter->arena_used_bytes()
    );
}

// =====================================================
// Setup
// =====================================================

void setup() {

    Serial.begin(921600);
    Serial.setTimeout(3000);

    delay(2000);

    Serial.println();
    Serial.println("ESP32-S3 TinyML Inference");
    Serial.println("Initializing TensorFlow Lite Micro...");

    printMemoryInfo();

    // Allocate tensor arena before interpreter initialization
    if (!allocateTensorArena()) {
        return;
    }

    // Load embedded model
    const tflite::Model* model = tflite::GetModel(g_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERROR schema");
        return;
    }

    // Register required TensorFlow Lite operations
    static tflite::MicroMutableOpResolver<6> resolver;

    if (
        resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddMaxPool2D() != kTfLiteOk ||
        resolver.AddReshape() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddRelu() != kTfLiteOk ||
        resolver.AddAveragePool2D() != kTfLiteOk
    ) {
        Serial.println("ERROR resolver");
        return;
    }

    // Initialize interpreter using dynamically allocated arena
    static tflite::MicroInterpreter instance(
        model,
        resolver,
        arena,
        kArenaBytes
    );

    interpreter = &instance;

    // Allocate model tensors
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERROR AllocateTensors");
        Serial.println("Try increasing TENSOR_ARENA_KB.");
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    // Validate input dimensions
    if (
        input->dims->size != 4 ||
        input->dims->data[0] != 1 ||
        input->dims->data[3] != 1 ||
        input->dims->data[1] != input->dims->data[2] ||
        (
            input->dims->data[1] != 32 &&
            input->dims->data[1] != 64
        )
    ) {
        Serial.println("ERROR input shape");
        return;
    }

    kPixels =
        (size_t)input->dims->data[1] *
        input->dims->data[2];

    // Validate quantized tensor contract
    if (
        input->type != kTfLiteInt8 ||
        output->type != kTfLiteInt8 ||
        input->bytes != kPixels ||
        output->bytes != 2 ||
        input->params.scale <= 0 ||
        output->params.scale <= 0
    ) {
        Serial.println("ERROR tensor contract");
        return;
    }

    // Display model information
    Serial.println("========== MODEL INFORMATION ==========");

    Serial.printf(
        "Input shape: %d x %d x %d\n",
        input->dims->data[1],
        input->dims->data[2],
        input->dims->data[3]
    );

    Serial.printf("Input pixels: %u\n",
                  (unsigned)kPixels);

    Serial.printf("Input scale: %.8f\n",
                  input->params.scale);

    Serial.printf("Input zero point: %d\n",
                  input->params.zero_point);

    Serial.printf("Output scale: %.8f\n",
                  output->params.scale);

    Serial.printf("Output zero point: %d\n",
                  output->params.zero_point);

    Serial.printf(
        "Tensor arena used: %u bytes\n",
        (unsigned)interpreter->arena_used_bytes()
    );

    Serial.printf("Free heap: %u bytes\n",
                  ESP.getFreeHeap());

    Serial.printf("Free PSRAM: %u bytes\n",
                  ESP.getFreePsram());

    Serial.println("=======================================");

    ready = true;

    announce();
}

// =====================================================
// Main inference loop
// =====================================================

void loop() {

    if (!Serial.available()) {
        delay(1);
        return;
    }

    int cmd = Serial.read();

    // Initialization status
    if (!ready) {
        if (cmd == 0xC3) {
            Serial.println("ERROR initialization failed");
        }
        return;
    }

    // Host readiness request
    if (cmd == 0xC3) {
        announce();
        return;
    }

    // Validate inference command
    if (cmd != 0xA5) {
        return;
    }

    // Validate synchronization byte
    char sync = 0;

    if (
        Serial.readBytes(&sync, 1) != 1 ||
        (uint8_t)sync != 0x5A
    ) {
        return;
    }

    // Receive image pixels
    if (Serial.readBytes((char*)pixels, kPixels) != kPixels) {
        Serial.println("ERROR frame");
        return;
    }

    // Convert image pixels into INT8 input tensor
    for (size_t i = 0; i < kPixels; i++) {

        int q = (int)lroundf(
            (pixels[i] / 255.0f) /
            input->params.scale
        ) + input->params.zero_point;

        q = q < -128 ? -128 : (q > 127 ? 127 : q);

        input->data.int8[i] = (int8_t)q;
    }

    // Measure neural network inference time
    uint32_t start = micros();

    TfLiteStatus status = interpreter->Invoke();

    uint32_t elapsed = micros() - start;

    if (status != kTfLiteOk) {
        Serial.println("ERROR invoke");
        return;
    }

    // Read quantized output
    int a = output->data.int8[0];
    int b = output->data.int8[1];

    // Dequantize output logits
    float s0 =
        (a - output->params.zero_point) *
        output->params.scale;

    float s1 =
        (b - output->params.zero_point) *
        output->params.scale;

    // Return classification and inference latency
    Serial.printf(
        "RESULT %d %.8f %.8f %lu\n",
        b > a ? 1 : 0,
        s0,
        s1,
        (unsigned long)elapsed
    );
}
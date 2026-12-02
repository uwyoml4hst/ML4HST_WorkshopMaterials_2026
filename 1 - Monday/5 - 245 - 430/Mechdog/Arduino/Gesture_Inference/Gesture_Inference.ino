
#include "Arduino.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "cam_init.h"
#include "Wire.h"

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "gesture_model.h"

// -------------------------------------------------------------------
// I2C Slave config — matches existing pipeline
// -------------------------------------------------------------------
#define I2C_SLAVE_ADDRESS  0x52
#define SDA_PIN            47
#define SCL_PIN            48
#define I2C_FREQ           100000

// -------------------------------------------------------------------
// Model / inference config
// -------------------------------------------------------------------
#define MODEL_INPUT_SIZE   96
#define MODEL_CHANNELS     3
#define NUM_CLASSES        5

// Confidence threshold — matches PC validation (0.75)
#define CONFIDENCE_THRESHOLD  0.75f

// Tensor arena — sized for MobileNetV2 alpha=0.75 at 96x96
constexpr int kTensorArenaSize = 450 * 1024;
uint8_t* tensor_arena = nullptr;

// Model class order — MUST match training CLASSES list exactly
// CLASSES = ['fist', 'thumbs_up', 'finger_gun', 'ok_symbol', 'no_gesture']
enum ModelClass {
  MODEL_FIST        = 0,
  MODEL_THUMBS_UP   = 1,
  MODEL_FINGER_GUN  = 2,
  MODEL_OK_SYMBOL   = 3,
  MODEL_NO_GESTURE  = 4
};

// I2C gesture IDs — matches gesture_action_test.ino on main ESP32
#define GESTURE_NONE        0x00
#define GESTURE_FIST        0x01
#define GESTURE_THUMBS_UP   0x02
#define GESTURE_FINGER_GUN  0x03
#define GESTURE_OK_SYMBOL   0x04

// -------------------------------------------------------------------
// TFLite globals
// -------------------------------------------------------------------
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// -------------------------------------------------------------------
// I2C state
// -------------------------------------------------------------------
static uint8_t current_gesture = GESTURE_NONE;
static uint8_t iic_reg         = 0x00;
static uint8_t iic_response[4] = {0, 0, 0, 0};

// debounce variables
static uint8_t debounce_gesture = GESTURE_NONE;
static uint8_t debounce_count = 0;
#define DEBOUNCE_TARGET 3

void onReceive(int len) {
  while (Wire.available()) iic_reg = Wire.read();
}

void onRequest() {
  if (iic_reg == 0x01) {
    iic_response[0] = current_gesture;
    iic_response[1] = 0x00;
    iic_response[2] = 0x00;
    iic_response[3] = 0x00;
    Wire.slaveWrite(iic_response, 4);
  }
}

// -------------------------------------------------------------------
// Convert RGB565 camera frame -> 96x96x3 int8 model input
// Nearest-neighbor downsample from QVGA (320x240) to 96x96
// -------------------------------------------------------------------
void preprocess_frame(camera_fb_t *fb, int8_t *out_buf,
                       float in_scale, int in_zero_point) {
  uint16_t *pixels = (uint16_t*)fb->buf;
  int src_w = fb->width;
  int src_h = fb->height;

  for (int y = 0; y < MODEL_INPUT_SIZE; y++) {
    int src_y = y * src_h / MODEL_INPUT_SIZE;
    for (int x = 0; x < MODEL_INPUT_SIZE; x++) {
      int src_x = x * src_w / MODEL_INPUT_SIZE;
      uint16_t px = pixels[src_y * src_w + src_x];

      // Byte-swap — camera DMA delivers big-endian RGB565
      px = (px >> 8) | (px << 8);

      // RGB565 -> RGB888
      uint8_t r = ((px >> 11) & 0x1F) << 3;
      uint8_t g = ((px >> 5)  & 0x3F) << 2;
      uint8_t b = (px & 0x1F) << 3;

      float r_f = r / 255.0f;
      float g_f = g / 255.0f;
      float b_f = b / 255.0f;

      int idx = (y * MODEL_INPUT_SIZE + x) * MODEL_CHANNELS;
      out_buf[idx + 0] = (int8_t)round(r_f / in_scale + in_zero_point);
      out_buf[idx + 1] = (int8_t)round(g_f / in_scale + in_zero_point);
      out_buf[idx + 2] = (int8_t)round(b_f / in_scale + in_zero_point);
    }
  }
}

// -------------------------------------------------------------------
// Map model output -> I2C gesture ID, applying confidence threshold
// Output tensor is float32 (inference_output_type = tf.float32)
// -------------------------------------------------------------------
uint8_t classify_output(TfLiteTensor* output) {
  float scores[NUM_CLASSES];
  if (output->type == kTfLiteInt8) {
    float out_scale = output->params.scale;
    int out_zero = output->params.zero_point;
    for (int i = 0; i < NUM_CLASSES; i++) {
      scores[i] = (output->data.int8[i] - out_zero) * out_scale;
    }
  } else {
    for (int i = 0; i < NUM_CLASSES; i++) {
      scores[i] = output->data.f[i];
    }
  }

  int best_idx = 0;
  float best_score = scores[0];
  for (int i = 1; i < NUM_CLASSES; i++) {
    if (scores[i] > best_score) {
      best_score = scores[i];
      best_idx = i;
    }
  }

  if (best_score < CONFIDENCE_THRESHOLD) {
    return GESTURE_NONE;
  }

  switch (best_idx) {
    case MODEL_FIST:        return GESTURE_FIST;
    case MODEL_THUMBS_UP:   return GESTURE_THUMBS_UP;
    case MODEL_FINGER_GUN:  return GESTURE_FINGER_GUN;
    case MODEL_OK_SYMBOL:   return GESTURE_OK_SYMBOL;
    case MODEL_NO_GESTURE:  return GESTURE_NONE;
    default:                return GESTURE_NONE;
  }
}

const char* gesture_name(uint8_t id) {
  switch(id) {
    case GESTURE_FIST:        return "FIST";
    case GESTURE_THUMBS_UP:   return "THUMBS_UP";
    case GESTURE_FINGER_GUN:  return "FINGER_GUN";
    case GESTURE_OK_SYMBOL:   return "OK_SYMBOL";
    default:                  return "NONE";
  }
}

void send_frame_jpeg() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    uint32_t zero = 0;
    Serial.write((uint8_t*)&zero, 4);
    return;
  }

  uint8_t *jpg_buf = NULL;
  size_t jpg_len = 0;
  bool converted = frame2jpg(fb, 80, &jpg_buf, &jpg_len);

  uint32_t len32 = converted ? (uint32_t)jpg_len : 0;
  Serial.write((uint8_t*)&len32, 4);
  if (converted && jpg_len > 0) {
    Serial.write(jpg_buf, jpg_len);
    free(jpg_buf);
  }
  Serial.flush();

  esp_camera_fb_return(fb);
}

// -------------------------------------------------------------------
// Debug — print raw and swapped pixel values for sanity checking
// -------------------------------------------------------------------
void debug_print_pixels() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[DEBUG] Capture failed");
    return;
  }

  uint16_t *pixels = (uint16_t*)fb->buf;
  int src_w = fb->width;
  int src_h = fb->height;

  Serial.printf("[DEBUG] Frame: %dx%d, format=%d\n", src_w, src_h, fb->format);

  // Sample 5 pixels from the center of the frame
  int center_y = src_h / 2;
  int center_x = src_w / 2;

  for (int i = 0; i < 5; i++) {
    int x = center_x + i * 4;
    uint16_t raw_px = pixels[center_y * src_w + x];
    uint16_t swapped_px = (raw_px >> 8) | (raw_px << 8);

    uint8_t r_raw = ((raw_px >> 11) & 0x1F) << 3;
    uint8_t g_raw = ((raw_px >> 5)  & 0x3F) << 2;
    uint8_t b_raw = (raw_px & 0x1F) << 3;

    uint8_t r_swap = ((swapped_px >> 11) & 0x1F) << 3;
    uint8_t g_swap = ((swapped_px >> 5)  & 0x3F) << 2;
    uint8_t b_swap = (swapped_px & 0x1F) << 3;

    Serial.printf("[DEBUG] pixel[%d] raw=0x%04x -> RGB(%3d,%3d,%3d) | swapped=0x%04x -> RGB(%3d,%3d,%3d)\n",
      i, raw_px, r_raw, g_raw, b_raw, swapped_px, r_swap, g_swap, b_swap);
  }

  esp_camera_fb_return(fb);
}

void send_preprocessed_frame() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    uint32_t zero = 0;
    Serial.write((uint8_t*)&zero, 4);
    return;
  }

  // Build a 96x96x3 RGB888 buffer using the EXACT same logic as preprocess_frame,
  // but store plain RGB888 bytes instead of quantized int8
  static uint8_t rgb_buf[MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3];

  uint16_t *pixels = (uint16_t*)fb->buf;
  int src_w = fb->width;
  int src_h = fb->height;

  for (int y = 0; y < MODEL_INPUT_SIZE; y++) {
    int src_y = y * src_h / MODEL_INPUT_SIZE;
    for (int x = 0; x < MODEL_INPUT_SIZE; x++) {
      int src_x = x * src_w / MODEL_INPUT_SIZE;
      uint16_t px = pixels[src_y * src_w + src_x];
      px = (px >> 8) | (px << 8);

      uint8_t r = ((px >> 11) & 0x1F) << 3;
      uint8_t g = ((px >> 5)  & 0x3F) << 2;
      uint8_t b = (px & 0x1F) << 3;

      int idx = (y * MODEL_INPUT_SIZE + x) * 3;
      rgb_buf[idx + 0] = r;
      rgb_buf[idx + 1] = g;
      rgb_buf[idx + 2] = b;
    }
  }

  esp_camera_fb_return(fb);

  uint8_t marker[4] = {0xAA, 0x55, 0xAA, 0x55};
  Serial.write(marker, 4);

  uint32_t len32 = sizeof(rgb_buf);
  Serial.write((uint8_t*)&len32, 4);
  Serial.write(rgb_buf, sizeof(rgb_buf));
  Serial.flush();
}

// -------------------------------------------------------------------
// Setup
// -------------------------------------------------------------------
void setup() {
  esp_log_level_set("*", ESP_LOG_ERROR);

  Serial.begin(115200);
  delay(1000);
  Serial.println("=== Gesture Inference ===");

  // --- Allocate tensor arena in PSRAM ---
  tensor_arena = (uint8_t*) ps_malloc(kTensorArenaSize);
  if (tensor_arena == nullptr) {
    Serial.println("[ERROR] Failed to allocate tensor arena in PSRAM");
    while (1) delay(1000);
  }
  Serial.printf("[INIT] Tensor arena allocated in PSRAM: %d bytes\n", kTensorArenaSize);

  // --- Camera ---
  if (!init_camera()) {
    Serial.println("[ERROR] Camera init failed");
    while (1) delay(1000);
  }
  Serial.println("[INIT] Camera ready");

  // --- I2C Slave ---
  Wire.begin((uint8_t)I2C_SLAVE_ADDRESS, SDA_PIN, SCL_PIN, I2C_FREQ);
  Wire.onReceive(onReceive);
  Wire.onRequest(onRequest);
  Serial.println("[INIT] I2C slave ready at 0x52");

  // --- TFLite Model ---
  model = tflite::GetModel(gesture_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] Model schema version mismatch");
    while (1) delay(1000);
  }

  static tflite::AllOpsResolver resolver;

  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize
  );
  interpreter = &static_interpreter;

  TfLiteStatus alloc_status = interpreter->AllocateTensors();
  if (alloc_status != kTfLiteOk) {
    Serial.println("[ERROR] AllocateTensors failed");
    while (1) delay(1000);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.println("[INIT] Model loaded");
  Serial.printf("[INIT] Input shape: %dx%dx%d, type=%d\n",
    input->dims->data[1], input->dims->data[2], input->dims->data[3], input->type);
  Serial.printf("[INIT] Output type=%d, size=%d\n", output->type, output->dims->data[1]);
  Serial.printf("[INIT] Tensor arena used: %d / %d bytes\n",
    interpreter->arena_used_bytes(), kTensorArenaSize);
  Serial.println("-----------------------------");
}

// -------------------------------------------------------------------
// Loop — capture, infer, update I2C gesture state
// -------------------------------------------------------------------
void loop() {
  if (Serial.available() > 0) {
    char cmd = Serial.read();
    if (cmd == 'D') {
      debug_print_pixels();
      return;
    }
    if (cmd == 'C') {
      send_frame_jpeg();
      return;
    }
    if (cmd == 'P') {
      send_preprocessed_frame();
      return;
    }
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[ERROR] Frame capture failed");
    delay(100);
    return;
  }

  // Get input quantization params
  float in_scale = input->params.scale;
  int in_zero = input->params.zero_point;

  // Preprocess directly into model input tensor
  preprocess_frame(fb, input->data.int8, in_scale, in_zero);
  esp_camera_fb_return(fb);

  // Run inference
  unsigned long t0 = millis();
  TfLiteStatus invoke_status = interpreter->Invoke();
  unsigned long inference_ms = millis() - t0;

  if (invoke_status != kTfLiteOk) {
    Serial.println("[ERROR] Inference failed");
    delay(100);
    return;
  }

  uint8_t gesture_id = classify_output(output);
  if (gesture_id == debounce_gesture) {
    debounce_count++;
    if (debounce_count >= DEBOUNCE_TARGET) {
      current_gesture = gesture_id;
      debounce_count = DEBOUNCE_TARGET; // cap it
    }
  } 
  else {
    debounce_gesture = gesture_id;
    debounce_count = 1;
  }

  float disp_scores[NUM_CLASSES];
  if (output->type == kTfLiteInt8) {
    float out_scale = output->params.scale;
    int out_zero = output->params.zero_point;
    for (int i = 0; i < NUM_CLASSES; i++) {
      disp_scores[i] = (output->data.int8[i] - out_zero) * out_scale;
    }
  } else {
    for (int i = 0; i < NUM_CLASSES; i++) {
      disp_scores[i] = output->data.f[i];
    }
  }

  Serial.printf("[INFER] %dms | scores: F=%.2f TU=%.2f FG=%.2f OK=%.2f NG=%.2f -> %s\n",
    inference_ms,
    disp_scores[0], disp_scores[1], disp_scores[2], disp_scores[3], disp_scores[4],
    gesture_name(gesture_id));
    
    delay(200);
}
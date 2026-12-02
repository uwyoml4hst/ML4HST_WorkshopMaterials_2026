/*
 * Test 3 — Gesture ID → MechDog Action
 *
 * Reads gesture ID from S3 CAM over I2C, maps it to
 * a MechDog action, executes it once per detection.
 *
 * Gesture map:
 *   0x01 = OPEN_PALM  → stand_four_legs
 *   0x02 = FIST       → sit_down
 *   0x03 = THUMBS_UP  → stand_two_legs
 *   0x04 = WAVE       → handshake
 *   0x05 = PEACE      → nodding_motion
 */

#include "Wire.h"
#include "HW_MechDog.h"

// IIC2 defined in Hiwonder.cpp — use directly
MechDog dog;

// --- IIC2 config ---
#define SDA2             19
#define SCL2             13
#define ESP32S3_IIC_ADDR 0x52
#define GESTURE_REG      0x01

// --- Gesture IDs --- updated
#define GESTURE_NONE        0x00
#define GESTURE_FIST        0x01
#define GESTURE_THUMBS_UP   0x02
#define GESTURE_FINGER_GUN  0x03
#define GESTURE_OK_SYMBOL   0x04

// --- Return to default after this many idle polls (3 sec at 200ms/poll) ---
#define IDLE_RETURN_COUNT    15

#define DEBOUNCE_COUNT    1

uint8_t last_gesture   = GESTURE_NONE;
uint8_t debounce_count = 0;
uint8_t idle_count = 0;
bool    action_running = false;

// -------------------------------------------------------------------
// Read 4 bytes from S3 CAM
// -------------------------------------------------------------------
int read_from_cam(uint8_t reg, uint8_t *buf, uint8_t len) {
  IIC2.beginTransmission(ESP32S3_IIC_ADDR);
  IIC2.write(reg);
  if (IIC2.endTransmission() != 0) return -1;

  IIC2.requestFrom((uint8_t)ESP32S3_IIC_ADDR, len);
  uint8_t i = 0;
  while (IIC2.available()) {
    if (i >= len) return -1;
    buf[i] = IIC2.read();
    i++;
  }
  return i;
}

// -------------------------------------------------------------------
// Map gesture ID to action name
// -------------------------------------------------------------------
const char* gesture_to_action(uint8_t gesture_id) {
  switch(gesture_id) {
    case GESTURE_FIST:        return "sit_down";
    case GESTURE_THUMBS_UP:   return "handshake";
    case GESTURE_FINGER_GUN:  return "pee";
    case GESTURE_OK_SYMBOL:   return "stretch_oneself";
    default:                  return nullptr;
  }
}

// -------------------------------------------------------------------
// Gesture name string for logging
// -------------------------------------------------------------------
const char* gesture_name(uint8_t id) {
  switch(id) {
    case GESTURE_FIST:        return "FIST";
    case GESTURE_THUMBS_UP:   return "THUMBS_UP";
    case GESTURE_FINGER_GUN:  return "FINGER_GUN";
    case GESTURE_OK_SYMBOL:   return "OK_SYMBOL";
    default:                  return "NONE";
  }
}

// -------------------------------------------------------------------
// Setup
// -------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("=== Gesture Action Test ===");

  // Initialize IIC2 for S3 CAM communication
  IIC2.begin(SDA2, SCL2);
  IIC2.setClock(100000);
  Serial.println("[INIT] IIC2 initialized");

  // Initialize MechDog — this moves servos to stand position
  Serial.println("[INIT] MechDog initializing...");
  dog.MechDog_init();
  Serial.println("[INIT] Waiting for S3 CAM to initialize...");
  delay(5000);
  Serial.println("[INIT] Starting gesture poll");
  Serial.println("[INIT] MechDog ready");
  Serial.println("---------------------------");
  Serial.println("Polling for gestures...");
}

// -------------------------------------------------------------------
// Loop
// -------------------------------------------------------------------
void loop() {
  if (dog.run_status() != 0) {
    delay(50);
    return;
  }
  action_running = false;

  uint8_t data[4] = {0, 0, 0, 0};
  int bytes_read = read_from_cam(GESTURE_REG, data, 4);

  if (bytes_read < 0) {
    Serial.println("[ERROR] Cannot reach S3 CAM");
    delay(500);
    return;
  }

  uint8_t gesture_id = data[0];

  // Debounce
  if (gesture_id == last_gesture && gesture_id != GESTURE_NONE) {
    debounce_count++;
    idle_count = 0;  // reset idle timer when gesture is present
  } else if (gesture_id == GESTURE_NONE) {
    debounce_count = 0;
    last_gesture = GESTURE_NONE;
    idle_count++;
  } else {
    debounce_count = 0;
    idle_count = 0;
    last_gesture = gesture_id;
  }

  // Return to default stance after idle threshold
  if (idle_count >= IDLE_RETURN_COUNT) {
    idle_count = 0;
    Serial.println("[DEFAULT] Returning to stand_four_legs");
    dog.action_run("stand_four_legs");
    delay(200);
    return;
  }

  Serial.print("[POLL] Gesture: ");
  Serial.print(gesture_name(gesture_id));
  Serial.print("  Debounce: ");
  Serial.print(debounce_count);
  Serial.print("/");
  Serial.println(DEBOUNCE_COUNT);

  if (debounce_count == DEBOUNCE_COUNT) {
    debounce_count = 0;
    const char* action = gesture_to_action(gesture_id);
    if (action != nullptr) {
      Serial.print("[ACTION] Triggering: ");
      Serial.println(action);
      dog.action_run(action);
    }
  }

  delay(200);
}
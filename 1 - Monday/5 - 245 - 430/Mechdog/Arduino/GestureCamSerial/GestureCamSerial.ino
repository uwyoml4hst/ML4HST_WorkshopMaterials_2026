#include "Arduino.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "cam_init.h"
#include "Wire.h"

// --- I2C Slave --- kept for forward compatibility with the gesture pipeline
#define I2C_SLAVE_ADDRESS  0x52
#define SDA_PIN            47
#define SCL_PIN            48
#define I2C_FREQ           100000

static uint8_t current_gesture = 0x00;
static uint8_t iic_reg         = 0x00;
static uint8_t iic_response[4] = {0, 0, 0, 0};

void onReceive(int len) {
  while (Wire.available()) iic_reg = Wire.read();
}

void onRequest() {
  if (iic_reg == 0x01) {
    iic_response[0] = current_gesture;
    Wire.slaveWrite(iic_response, 4);
  }
}

void setup() {
  // Suppress ESP-IDF info logs so they don't corrupt the binary protocol
  esp_log_level_set("*", ESP_LOG_ERROR);

  Serial.begin(921600);
  delay(500);

  if (!init_camera()) {
    while (1) delay(1000);
  }

  Wire.begin((uint8_t)I2C_SLAVE_ADDRESS, SDA_PIN, SCL_PIN, I2C_FREQ);
  Wire.onReceive(onReceive);
  Wire.onRequest(onRequest);
}

void loop() {
  if (Serial.available() > 0) {
    uint8_t cmd = Serial.read();

    if (cmd == 'C') {
      camera_fb_t *fb = esp_camera_fb_get();

      uint8_t *jpg_buf = NULL;
      size_t   jpg_len = 0;

      if (fb) {
        if (fb->format == PIXFORMAT_JPEG) {
          jpg_buf = fb->buf;
          jpg_len = fb->len;
        } else {
          frame2jpg(fb, 80, &jpg_buf, &jpg_len);
        }
      }

      uint32_t len32 = (uint32_t)jpg_len;
      Serial.write((uint8_t*)&len32, 4);
      if (jpg_buf && jpg_len > 0) {
        Serial.write(jpg_buf, jpg_len);
      }
      Serial.flush();

      if (fb) {
        if (fb->format != PIXFORMAT_JPEG && jpg_buf) {
          free(jpg_buf);
        }
        esp_camera_fb_return(fb);
      }
    }
  }
}
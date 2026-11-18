#!/bin/sh
set -e

# Generate authenticated password file if it doesn't already have user
touch /mosquitto/config/password_file
mosquitto_passwd -b /mosquitto/config/password_file "${MQTT_USERNAME:-edgeweed_operator}" "${MQTT_PASSWORD:-edgeweed_dev_password}"

exec /usr/sbin/mosquitto -c /mosquitto/config/mosquitto.conf


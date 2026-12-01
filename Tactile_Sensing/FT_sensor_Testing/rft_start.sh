#!/usr/bin/env bash
# rft_start.sh
# Robotous RFT sensor in one go:
#   1) launch the driver   2) set continuous output ON   3) echo /RFT_FORCE1
#
# Run ONLY from the workspace folder:
#   cd ~/Documents/Mtech/ME_698/Pramath/FT_sensor_Testing
#   ./rft_start.sh
#
# Press Ctrl+C once to stop: continuous output is switched OFF and the driver shuts down.

WS_DIR="$HOME/Documents/Mtech/ME_698/Pramath/FT_sensor_Testing"
SERVICE="/Ft_continuous"
TOPIC="/RFT_FORCE1"
LOG_FILE="$WS_DIR/rft_launch.log"
WAIT_SECONDS=30

# --- 0. Refuse to run anywhere except the workspace folder -------------------
if [ "$(pwd -P)" != "$(cd "$WS_DIR" 2>/dev/null && pwd -P)" ]; then
  echo "ERROR: run this script from $WS_DIR"
  echo "  cd $WS_DIR && ./rft_start.sh"
  exit 1
fi
if [ ! -f ./install/setup.bash ]; then
  echo "ERROR: ./install/setup.bash not found. Build the workspace first (colcon build)."
  exit 1
fi

# --- 1. Source ROS 2 Humble and the workspace ---------------------------------
source /opt/ros/humble/setup.bash
source ./install/setup.bash

# --- Clean shutdown on Ctrl+C or any exit -------------------------------------
LAUNCH_PID=""
cleanup() {
  trap - EXIT INT TERM
  echo
  echo "Stopping continuous output..."
  timeout 5 ros2 service call "$SERVICE" std_srvs/srv/SetBool "{data: false}" >/dev/null 2>&1
  if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "Stopping sensor driver..."
    kill -TERM "$LAUNCH_PID" 2>/dev/null
    wait "$LAUNCH_PID" 2>/dev/null
  fi
  echo "Done."
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# --- 2. Launch the driver in the background (was Terminal 1) ------------------
echo "Launching rft_sensor_serial (driver log: $LOG_FILE)..."
ros2 launch rft_sensor_serial rft_sensor_launch.py > "$LOG_FILE" 2>&1 &
LAUNCH_PID=$!

# --- 3. Wait until the driver offers the continuous-output service ------------
echo "Waiting for $SERVICE ..."
ready=false
for ((i = 0; i < WAIT_SECONDS; i++)); do
  if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "ERROR: driver stopped. Last lines of $LOG_FILE:"
    tail -n 20 "$LOG_FILE"
    exit 1
  fi
  if ros2 service list 2>/dev/null | grep -qx "$SERVICE"; then
    ready=true
    break
  fi
  sleep 1
done
if [ "$ready" != true ]; then
  echo "ERROR: $SERVICE did not appear within $WAIT_SECONDS s. Last lines of $LOG_FILE:"
  tail -n 20 "$LOG_FILE"
  exit 1
fi
sleep 2   # give the sensor time to finish initializing

# --- 4. Continuous output ON (was Terminal 2) ---------------------------------
echo "Setting continuous output ON..."
RESP=$(timeout 10 ros2 service call "$SERVICE" std_srvs/srv/SetBool "{data: true}" 2>&1)
if ! grep -q "success=True" <<< "$RESP"; then
  echo "ERROR: continuous output command failed:"
  echo "$RESP"
  exit 1
fi
echo "Continuous output ON."

# --- 5. Show the force/torque data (was Terminal 3) ---------------------------
echo "Showing $TOPIC  (press Ctrl+C to stop everything)"
ros2 topic echo "$TOPIC"

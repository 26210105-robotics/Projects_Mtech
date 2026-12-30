source /opt/ros/humble/setup.bash
source ~/Debojit_WS/addverb_ws/install/setup.bash
source ~/pen_ds_assemble_ws/install/setup.bash
unset CYCLONEDDS_URI ROS_DOMAIN_ID
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export PYTHONNOUSERSITE=1
export PYTHONPATH=~/pen_pydeps:$PYTHONPATH
ros2 daemon stop > /dev/null 2>&1; ros2 daemon start > /dev/null 2>&1
echo "real-robot ROS settings: RMW=$RMW_IMPLEMENTATION  domain=default"

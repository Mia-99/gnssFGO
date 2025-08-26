FROM osrf/ros:humble-desktop-full

ARG DEBIAN_FRONTEND=noninteractive

SHELL ["/bin/bash", "-c"]

# install dep
RUN apt update \
    && apt install -y \
    libgtk2.0-dev \
    freeglut3-dev \
    mesa-utils \
    ros-humble-ublox-serialization \
    libgeographic-dev \
    ros-humble-pcl-msgs \
    ros-humble-pcl-conversions \
    ros-humble-gps-msgs \
    ros-humble-nmea-msgs \
    ros-humble-novatel-gps-driver \
    ros-humble-novatel-gps-msgs \
    ros-humble-camera-calibration-parsers \
    libgoogle-glog-dev \
    ros-humble-geographic-msgs \
    ros-humble-marti-nav-msgs \
    libgeos++-dev  \
    libgeos3.10.2  \
    libgeos-c1v5  \
    libgeos-dev  \
    libgeos-doc \
    xterm

# eigen setup
RUN cd /usr/local/include \ 
    && ln -sf /usr/include/eigen3/Eigen Eigen \
    && ln -sf /usr/include/eigen3/unsupported unsupported

# build adapted mapviz
RUN mkdir -p /workspace/mapviz_ws/src \
    && cd /workspace/mapviz_ws/src \
    && git clone -b humble-dev https://github.com/rwth-irt/mapviz.git \
    && git clone https://github.com/swri-robotics/marti_common.git \
    && git clone https://github.com/swri-robotics/marti_messages.git \
    && cd /workspace/mapviz_ws \
    && source /opt/ros/humble/setup.bash \
    && colcon build

# build adapted gtsam
RUN mkdir -p /workspace/thirdparty \
    && cd /workspace/thirdparty \
    && git clone https://github.com/rwth-irt/gtsam.git \
    && cd /workspace/thirdparty/gtsam \
    && cmake -B build -DGTSAM_USE_SYSTEM_EIGEN=ON \
    && cmake --build build -j4 \
    && cmake -E chdir "build" make install -j

# build NumCpp
RUN cd /workspace/thirdparty \ 
    && git clone https://github.com/dpilger26/NumCpp.git \
    && cd /workspace/thirdparty/NumCpp \
    && cmake -B build \ 
    && cmake --build build --target install 

#     sudo apt update
# sudo apt install aptitude -y
# sudo aptitude install libgoogle-glog-dev
RUN apt update && apt install -y aptitude
RUN aptitude install -y libgoogle-glog-dev


# # build gnssfgo
# ENV CPATH="/opt/ros/humble/include/pcl_msgs:/opt/ros/humble/include/visualization_msgs"
# RUN mkdir -p /workspaces/fgo_ws/src \
#     && cd /workspaces/fgo_ws/src \
#     && git clone --recursive https://github.com/rwth-irt/gnssFGO.git \
#     && rm -rf /workspaces/fgo_ws/src/gnssFGO/novatel_oem7_utilities/novatel_oem7_driver

# # this command will build above pkg (high time and memory usage)
# RUN cd /workspaces/fgo_ws \
#     && source /opt/ros/humble/setup.bash \
#     && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

# # final update gnssFGO
# RUN echo "source /workspaces/mapviz_ws/install/setup.bash" >> ~/.bashrc \
#     && echo "source /workspaces/fgo_ws/install/setup.bash" >> ~/.bashrc

# # setup CMD for new shell
# CMD ["/usr/bin/bash"]

# add user
ARG USERNAME=v4rl
ARG USER_UID=1000
RUN useradd -m ${USERNAME} --uid=${USER_UID} && \
    usermod -aG sudo ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD: ALL" > /etc/sudoers.d/${USERNAME} && \
    chmod 0440 /etc/sudoers.d/${USERNAME}



export https_proxy=http://10.8.36.23:2080
export http_proxy=http://10.8.36.23:2080
apt update
apt install -y ffmpeg libvulkan1 mesa-vulkan-drivers vulkan-tools
cd /share/project/lyx/tmp
cp -r libnvidia-gl-535/* /
cp -r libnvidia-compute-535/* /
cp -r nvidia-utils/* /
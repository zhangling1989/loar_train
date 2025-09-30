FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel

ARG PIP_INDEX=https://pypi.org/simple

RUN apt update && apt install git -y && apt-get install git-lfs

RUN apt-get update && apt-get install vim -y && apt-get install openssh-server -y

RUN echo 'root:root' | chpasswd && service ssh restart

COPY ./sshd_config /etc/ssh/sshd_config

WORKDIR /app

# Change pip source
RUN pip config set global.index-url "${PIP_INDEX}" && \
    pip config set global.extra-index-url "${PIP_INDEX}" && \
    pip install --no-cache-dir --upgrade pip packaging wheel setuptools

# Install the requirements
COPY requirements.txt /app
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application into the image
COPY . /app

# Expose port 8000 for API service
ENV API_PORT=8000
EXPOSE 8000

# unset proxy
ENV http_proxy=
ENV https_proxy=

# Reset pip config
RUN pip config unset global.index-url && \
    pip config unset global.extra-index-url

ENTRYPOINT ["/bin/sh"]

CMD ["-c","sleep infinity"]
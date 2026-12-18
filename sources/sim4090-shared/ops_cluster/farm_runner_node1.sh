#!/bin/bash
# launcher for quota-aware farm runner (single instance)
mkdir -p /opt/rd_home/logs
exec /usr/bin/python3 /opt/rd_home/farm_runner.py

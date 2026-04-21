#!/usr/bin/env bash

if [ -z "$VIRTUAL_ENV" ]; then
  echo "No virtual environment is currently active."
  exit 0
fi

deactivate
echo "Virtual environment deactivated."

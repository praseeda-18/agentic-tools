#!/usr/bin/env bash
# Large public specs used only as retrieval distractors in the scaling benchmark.
set -e
mkdir -p "$(dirname "$0")/../data/scale" && cd "$(dirname "$0")/../data/scale"
curl -fsSL -o stripe.json https://raw.githubusercontent.com/stripe/openapi/master/openapi/spec3.json
curl -fsSL -o github.json https://raw.githubusercontent.com/github/rest-api-description/main/descriptions/api.github.com/api.github.com.json

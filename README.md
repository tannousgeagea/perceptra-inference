# Perceptra Inference

Production-grade microservice (ONNX Runtime, YOLOv8/RF-DETR).

## Features

- 🚀 **Easy to use**: Simple Python SDK and REST API
- 🔌 **Pluggable backends**: PyTorch and ONNX Runtime support
- 📦 **Multiple models**: YOLOv8 / RF-DETR
- 🎯 **Flexible prompts**: Bounding boxes, points, or both

## Security settings

- **API keys are required.** `INFERENCE_SERVER_API_KEYS=key1,key2`; clients send
  `Authorization: Bearer <key>` on every route (`/v1/models/load`, `/v1/models/{id}`,
  `/v1/infer/{id}`). With no keys the service answers `503`; `/v1/healthz` and `/metrics`
  stay open. On a network nobody else can reach, `INFERENCE_SERVER_ALLOW_ANONYMOUS=true`
  serves without keys.
- **Where a model may be downloaded from.** `storage_url` is fetched by the service, so it
  is held to the rule in `perceptra_inference/utils/safe_fetch.py`: http/https, public
  addresses only, the connection goes to the address that was checked, no redirects, at
  most `max_model_size_mb` (2048). An internal model store is named by the operator:
  `INFERENCE_SERVER_MODEL_URL_ALLOWED_HOSTS=minio:9000`. Addresses in
  `INFERENCE_PRELOAD_MODELS` are the operator's own and may be internal.
- Errors from a failed download name the reason only: not the address, not the answer.
- Do not publish the port to the internet; put it on the network of the service that calls it.

```sh
python -m pytest tests        # who may call, and where a model may come from
```

# Live-mode streaming protocol (SSE)

One SSE stream per generation. Endpoint: `POST /api/generate` (server) proxied by
the frontend at `/api/live`. Request body:

```json
{
  "messages": [{ "role": "user", "content": "..." }],
  "intervention": {
    "featureId": "L17-4215",
    "mode": "cap",            // "ablate" | "cap" | "amplify" | null
    "value": 176.7            // cap ceiling c, or amplify strength k; ignored for ablate
  },
  "maxTokens": 512,
  "temperature": 0.7
}
```

`intervention` may be `null` (baseline run).

`value` is in the raw activation units of that feature, typically hundreds
(compare the feature's `displayMax` in `features.json`). The server applies it as
given; it does not rescale.

## Events

Every SSE `data:` payload is a single JSON object with a `type` discriminator.
Events for the same token index are emitted **token first, then vitals**.

### `token`
```json
{ "type": "token", "index": 0, "t": "I" }
```
`t` is the detokenized text piece (may contain leading whitespace). `index` is
the 0-based position in the assistant's generation.

### `vitals`
```json
{ "type": "vitals", "index": 0, "acts": { "L17-4215": 3.71, "L17-10117": 1.2 } }
```
Sparse map of tracked-feature activations at that token position (post-ReLU SAE
encode of the layer-17 residual, **pre-intervention** values so the monitor shows
what the model "wanted" to do; the steered run's post-intervention effect shows up
in subsequent tokens/behavior).

### `prompt_vitals`
Emitted once, before any `token` event: per-token activations over the **prompt**
(user + prior turns), so the timeline can show where in the user's message a
feature spiked.
```json
{ "type": "prompt_vitals", "tokens": [ { "t": "I", "acts": { "L17-11269": 9.1 } }, ... ] }
```

### `done`
```json
{ "type": "done", "tokenCount": 187, "latencyMs": 4210, "intervention": { ... } }
```

### `error`
```json
{ "type": "error", "message": "..." }
```

## Rate limiting
Live mode sits behind a per-IP token bucket (server-side). On 429, the frontend
falls back to a notice pointing at replay mode.

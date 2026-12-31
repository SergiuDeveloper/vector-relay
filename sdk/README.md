# vector-relay

The Python library for [VectorRelay](https://github.com/SergiuDeveloper/vector-relay): run DQL filters over datasets,
filter live data as it arrives, read the results as PyTorch or Hugging Face datasets, and push them to the Hub.

```bash
pip install https://github.com/SergiuDeveloper/vector-relay/releases/latest/download/vector_relay-0.1.0-py3-none-any.whl
```

```python
import vector_relay as vr
client = vr.Client(api_key="vr_...", base_url="https://vector-relay.com")

# a dataset on the Hub
job = client.run("prj_123").wait()
for row in job.rows():
    ...

# live data: write what you want; rows are filtered as they arrive
live = vr.Live(client, "support tickets", "Keep tickets about billing, and add a column with their urgency.")
for row in live.run(my_stream(), on_row=train_step):
    ...
```

The first `Live` run compiles the constitution, saves the DQL as `support-tickets.dql` next to your code, and creates a
project of that name on your dashboard. See the main README for more.

While VectorRelay calibrates to a stream's rules, the first batches are much slower than the rest. The stream warns
once (a `vector_relay.CalibratingWarning`), sets `live.calibrating`, puts `"calibrating"` in the stats `on_batch`
gets, and says when calibration is done.

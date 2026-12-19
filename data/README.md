# Data

The data is not included (the METR-LA file is larger than 50 MB). Put it here:

```
data/raw/metr-la.h5
data/raw/sensor_graph/adj_mx.pkl
data/raw/sensor_graph/graph_sensor_ids.txt
data/raw/sensor_graph/graph_sensor_locations.csv
data/raw/sensor_graph/distances_la_2012.csv
```

`metr-la.h5` can be downloaded from the [DCRNN repository](https://github.com/liyaguang/DCRNN) (see its README for the data links): 207 sensors, 34,272 time steps at 5-minute intervals (March–June 2012), speeds in mph.

The sensor graph comes from the DCRNN repository (Li et al., 2018):

```bash
mkdir -p data/raw/sensor_graph
BASE=https://github.com/liyaguang/DCRNN/raw/master/data/sensor_graph
for f in adj_mx.pkl distances_la_2012.csv graph_sensor_ids.txt graph_sensor_locations.csv; do
    curl -L -o data/raw/sensor_graph/$f $BASE/$f
done
```

The code only uses `adj_mx.pkl`; `graph_sensor_locations.csv` (sensor positions) and `distances_la_2012.csv` (road distances the graph is built from) are there for reference only.

In the `.h5` file a value of 0.0 is a missing reading, not a zero speed: the code masks it in the loss and in the metrics, and flags it to the model through a dedicated input channel.

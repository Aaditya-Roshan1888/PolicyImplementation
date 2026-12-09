from torch_geometric.data import Data

graph = Data(
    x=node_features,
    edge_index=edge_index,
    edge_attr=edge_features,
    y=label
)
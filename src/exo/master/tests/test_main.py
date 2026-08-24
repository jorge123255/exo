from exo.master.main import instance_backend_priority
from exo.shared.types.backends import Backend
from exo.shared.types.common import NodeId


def test_instance_backend_priority():
    node_id = NodeId()

    assert instance_backend_priority(
        [node_id], {node_id: [Backend.MlxCpu, Backend.MlxCuda]}
    ) == 0
    assert instance_backend_priority(
        [node_id], {node_id: [Backend.MlxCpu, Backend.MlxMetal]}
    ) == 1
    assert instance_backend_priority([node_id], {node_id: [Backend.MlxCpu]}) == 2

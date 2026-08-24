from exo.api.main import _instance_is_ready
from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.common import NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.worker.instances import InstanceId, MlxRingInstance
from exo.shared.types.worker.runners import (
    RunnerId,
    RunnerReady,
    RunnerRunning,
    RunnerWarmingUp,
    ShardAssignments,
)
from exo.shared.types.worker.shards import PipelineShardMetadata


def test_instance_is_ready_only_after_every_runner_warms_up() -> None:
    model = ModelCard(
        model_id=ModelId("test-model"),
        storage_size=Memory.from_kb(1),
        n_layers=2,
        hidden_size=2,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxCpu],
    )
    runners = [RunnerId("runner-0"), RunnerId("runner-1")]
    shards = {
        runner: PipelineShardMetadata(
            model_card=model,
            device_rank=rank,
            world_size=2,
            start_layer=rank,
            end_layer=rank + 1,
            n_layers=2,
        )
        for rank, runner in enumerate(runners)
    }
    instance = MlxRingInstance(
        instance_id=InstanceId("instance"),
        shard_assignments=ShardAssignments(
            model_id=model.model_id,
            runner_to_shard=shards,
            node_to_runner={
                NodeId(f"node-{i}"): runner for i, runner in enumerate(runners)
            },
        ),
        hosts_by_node={},
        ephemeral_port=50000,
    )
    assert not _instance_is_ready(instance, {})
    assert not _instance_is_ready(instance, {runners[0]: RunnerReady()})
    assert not _instance_is_ready(
        instance,
        {runners[0]: RunnerReady(), runners[1]: RunnerWarmingUp()},
    )
    assert _instance_is_ready(
        instance,
        {runners[0]: RunnerReady(), runners[1]: RunnerRunning()},
    )

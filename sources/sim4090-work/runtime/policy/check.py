"""Check model imports, CLI configuration, and the installed math backends."""

import asyncio
from importlib import metadata
import sys

import torch


def check_source(policy, cli_args):
    import setup_policy_server
    from client_server.ws.model_client import WsModelClient
    from client_server.ws.model_server import PolicyServer
    from XPolicyLab.utils.process_data import get_robot_action_dim_info

    sys.argv = [setup_policy_server.__file__, *cli_args]
    config = setup_policy_server.parse_args_and_config()
    model = setup_policy_server.eval_function_decorator(
        f"XPolicyLab.policy.{config['policy_name']}.model", "Model"
    )
    dims = get_robot_action_dim_info(config["env_cfg_type"])
    assert config["protocol"] == "ws" and dims["ee_dim"] == [1, 1], (config, dims)
    print(f"entrypoint={setup_policy_server.__file__}")
    print(f"adapter={sys.modules[model.__module__].__file__}")
    print(f"protocol={config['protocol']} server={PolicyServer.__name__} client={WsModelClient.__name__}")
    print(f"robot={config['env_cfg_type']} dims={dims} action_type={config['action_type']}")
    if policy == "pi05":
        import openpi
        from lerobot.datasets import lerobot_dataset
        from openpi.training import config as openpi_config

        train = openpi_config.get_config(config["train_config_name"])
        assert train.model.pi05 and train.model.action_horizon == 50
        assert config["action_dim"] == 14 and config["repo_id"] == "arx_x5_sim"
        print(f"openpi={openpi.__file__} lerobot={lerobot_dataset.__file__}")
        print(f"train_config={train.name} repo_id={config['repo_id']} horizon={train.model.action_horizon}")
    else:
        import inspect
        from flash_attn import flash_attn_func
        from wall_x.model.core.ops import _cuda_ext, _cuda_ext_bin, _cuda_ext_exact_bin
        from wall_x.serving.keyframe_memory.wrapper import KeyframeMemoryModelWrapper
        from wall_x.serving.robodojo import memory_policy
        from wall_x.trainer.adapters import ADAPTER_REGISTRY, format_adapter_error

        _cuda_ext.load()
        adapter = ADAPTER_REGISTRY.get("qwen3_5")
        assert adapter is not None, format_adapter_error("qwen3_5")
        qwen = adapter.model_class()
        print(f"wall_x_wrapper={inspect.getfile(KeyframeMemoryModelWrapper)} qwen={qwen.__name__}")
        assert config["action_chunk_length"] == 32 and config["replan_steps"] == 16
        assert config["action_type"] == "ee"
        print(f"wall_x={memory_policy.__file__} flash_attn={inspect.getfile(flash_attn_func)}")
        print(f"compiled_ops={_cuda_ext_bin.__file__}, {_cuda_ext_exact_bin.__file__}")
        print(f"chunk={config['action_chunk_length']} replan={config['replan_steps']} norm={config['norm_key']}")


async def check_transport(policy):
    import numpy as np
    from client_server.ws.model_client import WsModelClient
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.utils.process_data import encode_image_bit

    image = np.full((32, 32, 3), [30, 120, 220], dtype=np.uint8)

    class TransportModel:
        def reset(self):
            self.action = None
            return {"reset": True}

        def update_obs(self, obs):
            rgb = obs["vision"]["cam_head"]["color"]
            assert rgb.shape == image.shape
            assert np.max(np.abs(rgb.astype(int) - image)) <= 3
            self.action = np.asarray([1.0, 2.0], dtype=np.float32)

        def get_action(self):
            return self.action

        def infer(self, obs):
            self.update_obs(obs)
            return self.get_action()

    def round_trip(url):
        client = WsModelClient(url=url, evaluation_id="migration-transport", trial_id="test")
        try:
            assert client.call(func_name="reset") == {"reset": True}
            obs = {"vision": {"cam_head": {"color": encode_image_bit(image)}}}
            if policy == "pi05":
                client.call(func_name="update_obs", obs=obs)
                action = client.call(func_name="get_action")
                methods = "reset/update_obs/get_action"
            else:
                action = client.call(func_name="infer", obs=obs)
                methods = "reset/infer"
            np.testing.assert_array_equal(action, [1.0, 2.0])
            print(f"ws_transport={url} methods={methods} RGB=ok mock_result={action.tolist()}")
        finally:
            client.close()

    server = PolicyServer(TransportModel(), PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        await asyncio.to_thread(round_trip, server.url)
    finally:
        await server.stop()


def check_torch(device):
    value = torch.arange(4, device=device, dtype=torch.float32)
    assert torch.dot(value, value).item() == 14, value
    if device == "cuda":
        assert torch.cuda.device_count() == 1, torch.cuda.device_count()
        capability = torch.cuda.get_device_capability()
        print(f"torch_cuda_device={torch.cuda.get_device_name()} capability={capability} dot=14")
    else:
        print("torch_cpu_dot=14")


def check_jax(device):
    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    expected = "gpu" if device == "cuda" else "cpu"
    assert len(devices) == 1 and devices[0].platform == expected, devices
    value = jnp.arange(4, dtype=jnp.float32)
    assert float(jax.jit(jnp.dot)(value, value)) == 14
    print(f"jax_device={devices[0]} jitted_dot=14")
    if device == "cuda":
        @jax.jit
        def conv(image, kernel):
            return jax.lax.conv_general_dilated(image, kernel, (1, 1), "VALID")

        image = jnp.ones((1, 1, 8, 8), dtype=jnp.bfloat16)
        kernel = jnp.ones((1, 1, 3, 3), dtype=jnp.bfloat16)
        compiled = conv.lower(image, kernel).compile()
        output = compiled(image, kernel)
        assert output.shape == (1, 1, 6, 6) and bool(jnp.all(output == 9))
        uses_cudnn = "cudnn" in (compiled.as_text() or "").lower()
        print(f"jax_bf16_conv={output.shape} value=9 cudnn_in_hlo={uses_cudnn}")


def check_wallx_kernels():
    from flash_attn import flash_attn_func
    from torch.nn.functional import scaled_dot_product_attention, silu
    from wall_x.model.core.ops import pos_embed_interp, silu_and_mul

    torch.manual_seed(0)
    with torch.inference_mode():
        query = torch.randn((1, 64, 4, 64), dtype=torch.bfloat16, device="cuda")
        got = flash_attn_func(query, query, query, dropout_p=0.0, causal=False)
        heads_first = query.transpose(1, 2)
        expected = scaled_dot_product_attention(heads_first, heads_first, heads_first).transpose(1, 2)
        torch.testing.assert_close(got, expected, rtol=0.02, atol=0.02)
        print(f"flash_attn_shape={tuple(got.shape)} max_abs_error={(got-expected).abs().max().item():.6g}")
        inputs = torch.randn((4, 128), dtype=torch.bfloat16, device="cuda")
        assert silu_and_mul.backend == "cuda", silu_and_mul.backend
        output = silu_and_mul(inputs, inputs)
        torch.testing.assert_close(output, silu(inputs) * inputs, rtol=0.02, atol=0.02)
        print(f"wall_x_silu_and_mul={tuple(output.shape)} backend={silu_and_mul.backend}")
        grid = torch.tensor([[1, 4, 4]], dtype=torch.int32, device="cuda")
        positions = torch.randn((16, 64), device="cuda")
        assert pos_embed_interp.backend == "cuda", pos_embed_interp.backend
        interpolated = pos_embed_interp(grid, positions, 4, 1, total_output_tokens=16)
        torch.testing.assert_close(interpolated, positions, rtol=0, atol=0)
        print(f"wall_x_pos_embed_interp={tuple(interpolated.shape)} backend={pos_embed_interp.backend} exact=ok")
    torch.cuda.synchronize()


def main():
    policy, device, *cli_args = sys.argv[1:]
    packages = ["numpy", "torchvision", "transformers", "websockets"]
    if policy == "pi05":
        assert sys.version_info[:2] == (3, 11) and torch.__version__ == "2.7.0+cu128"
        packages += ["jax", "jaxlib", "jax-cuda12-plugin", "flax", "orbax-checkpoint", "lerobot"]
    else:
        assert sys.version_info[:2] == (3, 10) and torch.__version__ == "2.10.0+cu128"
        packages += ["flash-attn", "flash-linear-attention"]
    assert torch.version.cuda == "12.8", torch.version.cuda
    cxx11_abi = torch.compiled_with_cxx11_abi()
    if policy == "wallx":
        assert cxx11_abi, "Old WallX extensions require Torch CXX11 ABI"
    print(f"python={sys.version.split()[0]} torch={torch.__version__} CUDA={torch.version.cuda} cxx11_abi={cxx11_abi}")
    print(" ".join(f"{name}={metadata.version(name)}" for name in packages))
    check_torch(device)
    if policy == "pi05":
        check_jax(device)
    if device == "cpu":
        check_source(policy, cli_args)
        asyncio.run(check_transport(policy))
    elif policy == "wallx":
        check_wallx_kernels()


if __name__ == "__main__":
    main()

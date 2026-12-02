import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

# gen_compose.py lives under docker/, while pytest only adds src/ to sys.path.
GEN_COMPOSE_PATH = Path(__file__).resolve().parents[2] / "docker" / "gen_compose.py"


def load_gen_compose():
    spec = importlib.util.spec_from_file_location("gen_compose", GEN_COMPOSE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_compose"] = module
    spec.loader.exec_module(module)
    return module


gen_compose = load_gen_compose()


def reload_gen_compose(
    monkeypatch,
    protocol: str | None = None,
    host: str | None = "syslog.example",
):
    monkeypatch.setenv("CLIMATECLAW_DEV", "0")
    if host is None:
        monkeypatch.delenv("CLIMATECLAW_SYSLOG_HOST", raising=False)
    else:
        monkeypatch.setenv("CLIMATECLAW_SYSLOG_HOST", host)
    monkeypatch.setenv("CLIMATECLAW_SYSLOG_PORT", "5514")
    if protocol is None:
        monkeypatch.delenv("CLIMATECLAW_SYSLOG_PROTOCOL", raising=False)
    else:
        monkeypatch.setenv("CLIMATECLAW_SYSLOG_PROTOCOL", protocol)
    return load_gen_compose()


def test_project_mapping_returns_preview_mounts_and_website():
    assert gen_compose.preview_paths_for_project("nextgems") == [
        "/work/ch1187/clint/nextgems/share/preview/climateclaw",
    ]
    assert gen_compose.website_for_project("nextgems") == "https://gems.dkrz.de"


def test_unknown_project_exits_with_valid_project_names(capsys):
    with pytest.raises(SystemExit) as exc_info:
        gen_compose.preview_paths_for_project("unknown")

    assert exc_info.value.code == 1
    assert "ERROR: unknown project 'unknown'" in capsys.readouterr().err


def test_set_environment_adds_value_when_environment_missing():
    service = {}

    gen_compose.set_environment(service, "KEY", "value")

    assert service["environment"] == ["KEY=value"]


def test_set_environment_updates_dict_environment():
    service = {"environment": {"KEY": "old", "OTHER": "kept"}}

    gen_compose.set_environment(service, "KEY", "new")

    assert service["environment"] == {"KEY": "new", "OTHER": "kept"}


def test_set_environment_replaces_list_environment_value():
    service = {"environment": ["KEY=old", "OTHER=kept"]}

    gen_compose.set_environment(service, "KEY", "new")

    assert service["environment"] == ["OTHER=kept", "KEY=new"]


def test_set_environment_rejects_unknown_environment_shape():
    with pytest.raises(
        TypeError, match="service environment must be a mapping or a list"
    ):
        gen_compose.set_environment({"environment": "KEY=old"}, "KEY", "new")


def test_expand_service_adds_preview_mounts_to_replicas():
    services = gen_compose.expand_service(
        "code-server",
        {"volumes": ["/work:/work:ro"]},
        replicas=2,
        preview_paths=["/preview/a", "/preview/b"],
    )

    assert services["code-server-1"]["volumes"] == [
        "/work:/work:ro",
        "/preview/a:/app/cache:rw",
        "/preview/b:/app/cache:rw",
    ]
    assert services["code-server-2"]["volumes"] == [
        "/work:/work:ro",
        "/preview/a:/app/cache:rw",
        "/preview/b:/app/cache:rw",
    ]


def test_expand_service_without_preview_paths_keeps_volumes_unchanged():
    services = gen_compose.expand_service(
        "web-search-server",
        {"volumes": ["/logs:/app/logs"]},
        replicas=1,
    )

    assert services["web-search-server-1"]["volumes"] == ["/logs:/app/logs"]


def test_generated_compose_sets_project_env_and_code_server_mounts(
    tmp_path,
    monkeypatch,
):
    compose_path = tmp_path / "docker-compose.yml"
    compose_path.write_text(
        yaml.dump(
            {
                "services": {
                    "climateclaw": {
                        "image": "climateclaw",
                        "environment": ["EXISTING=kept"],
                        "networks": ["climateclaw"],
                    },
                    "code-server": {
                        "image": "code-server",
                        "volumes": ["/work:/work:ro"],
                        "networks": ["climateclaw"],
                    },
                    "mongodb": {
                        "image": "mongodb",
                        "networks": ["climateclaw"],
                    },
                },
                "networks": {"climateclaw": {"driver": "bridge"}},
            },
            sort_keys=False,
        )
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gen_compose.py", str(compose_path), "codes"],
    )
    monkeypatch.setenv("CLIMATECLAW_BACKEND_REPLICAS", "1")
    monkeypatch.setenv("CLIMATECLAW_LITELLM_REPLICAS", "1")
    monkeypatch.setenv("CLIMATECLAW_AVAILABLE_MCP_SERVERS", "code-server")
    monkeypatch.setenv("CLIMATECLAW_CODE_SERVER_REPLICAS", "1")

    gen_compose.main()

    generated = yaml.safe_load((tmp_path / "docker-compose.scaled.yml").read_text())
    climateclaw_env = generated["services"]["climateclaw-1"]["environment"]
    assert climateclaw_env == [
        "EXISTING=kept",
        "CLIMATECLAW_PROJECT_NAME=codes",
        "CLIMATECLAW_PROJECT_WEBSITE=https://codes.dkrz.de",
    ]
    assert generated["services"]["code-server-1"]["volumes"] == [
        "/work:/work:ro",
        "/work/kd1418/codes/work/share/preview/climateclaw:/app/cache:rw",
    ]


@pytest.mark.parametrize("with_litellm", [True, False])
def test_generated_compose_routes_litellm_only_when_defined(
    tmp_path, monkeypatch, with_litellm
):
    services = {
        "climateclaw": {
            "image": "climateclaw",
            "networks": ["climateclaw"],
            **(
                {"depends_on": {"litellm": {"condition": "service_healthy"}}}
                if with_litellm
                else {}
            ),
        },
        "mongodb": {"image": "mongodb", "networks": ["climateclaw"]},
    }
    if with_litellm:
        services["litellm"] = {"image": "litellm", "networks": ["climateclaw"]}

    compose_path = tmp_path / "docker-compose.yml"
    compose_path.write_text(
        yaml.dump(
            {"services": services, "networks": {"climateclaw": {"driver": "bridge"}}},
            sort_keys=False,
        )
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gen_compose.py", str(compose_path)])
    monkeypatch.delenv("CLIMATECLAW_PROJECT_NAME", raising=False)
    monkeypatch.setenv("CLIMATECLAW_BACKEND_REPLICAS", "1")
    monkeypatch.setenv("CLIMATECLAW_LITELLM_REPLICAS", "2")
    monkeypatch.setenv("CLIMATECLAW_AVAILABLE_MCP_SERVERS", "")

    gen_compose.main()

    generated = yaml.safe_load((tmp_path / "docker-compose.scaled.yml").read_text())
    haproxy = generated["services"]["haproxy"]
    aliases = haproxy["networks"]["climateclaw"]["aliases"]
    haproxy_cfg = (tmp_path / "haproxy.cfg").read_text()

    if with_litellm:
        assert {"litellm-1", "litellm-2"} <= set(generated["services"])
        assert "litellm" in aliases
        assert "backend be_litellm" in haproxy_cfg
        assert set(generated["services"]["climateclaw-1"]["depends_on"]) == {
            "litellm-1",
            "litellm-2",
        }
    else:
        assert not any(name.startswith("litellm") for name in generated["services"])
        assert "litellm" not in aliases
        assert "litellm" not in haproxy_cfg


def test_get_syslog_target_accepts_tcp_and_udp(monkeypatch):
    module = reload_gen_compose(monkeypatch)
    assert module.get_syslog_target() == "tcp@syslog.example:5514"

    module = reload_gen_compose(monkeypatch, protocol="udp")
    assert module.get_syslog_target() == "udp@syslog.example:5514"


def test_get_syslog_target_warns_for_invalid_protocol(monkeypatch):
    module = reload_gen_compose(monkeypatch, protocol="tpc")

    with pytest.warns(UserWarning, match="remote syslog disabled"):
        assert module.get_syslog_target() is None


def test_get_syslog_target_warns_when_host_is_missing(monkeypatch):
    module = reload_gen_compose(monkeypatch, host=None)

    with pytest.warns(UserWarning, match="remote syslog disabled"):
        assert module.get_syslog_target() is None


def test_generate_haproxy_continues_without_remote_syslog(monkeypatch):
    module = reload_gen_compose(monkeypatch, host=None)

    with pytest.warns(UserWarning, match="remote syslog disabled"):
        config = module.generate_haproxy(
            services={
                "climateclaw": {},
                "litellm": {},
            },
            backend_n=1,
            backend_port="8502",
            litellm_n=1,
            server_list=[],
            replica_dict={},
            port_dict={},
            timeout=600,
        )

    assert "log stdout format raw local0 info" in config
    assert "stats socket /var/run/haproxy.sock mode 660 level admin" in config
    assert "log tcp@" not in config
    assert "log udp@" not in config

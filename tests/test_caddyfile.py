from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_caddyfile_disables_http3_and_clears_alt_svc():
    caddyfile = (REPOSITORY_ROOT / "Caddyfile").read_text(encoding="utf-8")

    assert "protocols h1 h2" in caddyfile
    assert "h3" not in caddyfile
    assert 'header Alt-Svc "clear"' in caddyfile
    assert "encode gzip" in caddyfile
    assert "zstd" not in caddyfile


def test_deploy_workflow_recreates_caddy_for_bind_mounted_config():
    deploy_workflow = (REPOSITORY_ROOT / ".github" / "workflows" / "deploy.yml").read_text(
        encoding="utf-8"
    )

    assert (
        "docker compose --profile mlflow up -d --force-recreate --no-deps caddy" in deploy_workflow
    )

# TailoredTasteTuner
個々人の嗜好にあった味、ブレンドをチューニングできるダッシュボード

## MCPサーバー

VS CodeでMCPサーバーを使う場合は、リポジトリを開いて `.vscode/mcp.json` の
`tailored-taste-tuner` サーバーを起動してください。VS CodeのMCP機能から、
`poetry run python -m src.mcp_server` がstdioで起動します。

<details>
<summary>VS Codeでのサーバー起動手順</summary>

1. コマンドパレットから `MCP: List Servers` を実行
2. `tailored-taste-tuner` を選択
3. `Start Server` または `Restart Server` を実行
4. サーバーが表示されない場合は `Developer: Reload Window` を実行

</details>

WSL内でBigQueryのApplication Default Credentialsを利用する場合は、初回に次を実行してください。

```bash
gcloud auth application-default login
gcloud config set project <PROJECT_ID>
gcloud auth application-default set-quota-project <PROJECT_ID>
```

`<PROJECT_ID>` は、`taste_logs.coffee_blend_logs` が存在するGCPプロジェクトIDです。
`gcloud config get-value project` で、設定したプロジェクトIDが表示されることを確認してください。

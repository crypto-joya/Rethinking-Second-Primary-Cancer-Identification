#!/usr/bin/env python3
"""Restart only a recognized, idle local SPC Workbench; leave Ollama running."""
import fcntl
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

import app


def shutdown_idle_workbench(request):
    bootstrap = request('/api/bootstrap')
    if not isinstance(bootstrap, dict) or not isinstance(bootstrap.get('token'), str) or not any(
        isinstance(method,dict) and method.get('id') == 'E1_UI' for method in bootstrap.get('methods', [])
    ):
        raise app.RunError('该端口未返回可识别的SPC工作台；未关闭任何程序。')
    runs = request('/api/runs')
    if not isinstance(runs, list):
        raise app.RunError('无法核对批次状态，未关闭工作台。')
    if any(run.get('status') in ('running','pausing') for run in runs):
        raise app.RunError('旧工作台有批次正在运行。请先点击“暂停批次”，待本例结束后再重新启动。')
    result = request('/api/shutdown', {}, {'X-SPC-Token':bootstrap['token']})
    if result.get('status') != 'closing':
        raise app.RunError('旧工作台未确认关闭，请在原启动终端按Control+C后重试。')
    return bootstrap.get('version','未知')


def main():
    data = app.ROOT/'LOCAL_DATA_PRIVATE'/'v0_1'
    port = 8766
    try:
        port = int(json.loads((data/'server.json').read_text())['port'])
    except (OSError,ValueError,KeyError):
        pass
    if not 1 <= port <= 65535:
        raise app.RunError('保存的端口无效，请使用普通启动文件。')
    url = f'http://127.0.0.1:{port}'
    api = app.Ollama(url)
    def request(path, body=None, headers=None):
        req = urllib.request.Request(url+path, data=json.dumps(body).encode() if body is not None else None,
            headers={'Content-Type':'application/json', **(headers or {})})
        with api.opener.open(req,timeout=5) as response:
            return json.load(response)
    try:
        old_version = shutdown_idle_workbench(request)
        print(f'旧工作台{old_version}已请求关闭，准备启动{app.APP_VERSION}。Ollama保持运行。',flush=True)
        # Wait for the old app's listener to close without taking its port or
        # killing a process. An active batch is already rejected above.
        for _ in range(50):
            try:
                request('/api/bootstrap')
            except (urllib.error.URLError,OSError):
                break
            time.sleep(.1)
        else:
            raise app.RunError('旧工作台尚未退出，请在原启动终端按Control+C后再启动。')
        data.mkdir(parents=True,exist_ok=True)
        with (data/'server.lock').open('a') as guard:
            for _ in range(50):
                try:
                    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    fcntl.flock(guard,fcntl.LOCK_UN)
                    break
                except BlockingIOError:
                    time.sleep(.1)
            else:
                raise app.RunError('旧工作台仍在保存数据，请稍后再启动。')
    except urllib.error.HTTPError as error:
        raise app.RunError(f'旧服务未接受重启请求（HTTP {error.code}），未强制关闭任何程序。') from None
    except urllib.error.URLError:
        print('未连接到已有工作台，直接启动当前版本。',flush=True)
    sys.argv = ['app.py','--port',str(port)]
    return app.main()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (app.RunError,OSError,ValueError) as error:
        print(str(error))
        sys.exit(1)

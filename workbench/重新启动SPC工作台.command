#!/bin/zsh
cd "${0:A:h}"
if ! command -v python3 >/dev/null 2>&1; then
  print '请先安装Python 3.10或更新版本。按任意键关闭。'
  read -k 1
  exit 1
fi
python3 restart_workbench.py
if [[ $? -ne 0 ]]; then
  print '重启未完成，请查看上面的提示。按任意键关闭。'
  read -k 1
fi

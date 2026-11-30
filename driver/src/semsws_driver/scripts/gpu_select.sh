#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Bundled with semsws-driver. Shows a rank the GPUs of its slot, chosen on
# the node it runs on: SEMSWS_GPU_INDICES are positions in what that node
# shows the job ($SEMSWS_GPU_VAR as the site set it -- a scheduler that hands
# out part of a node lists those GPUs there, by index or UUID, and each node
# has its own), or plain device indices where the site lists nothing. The
# launch node cannot choose for another node: its UUIDs are not there.
var="${SEMSWS_GPU_VAR:-CUDA_VISIBLE_DEVICES}"
eval "site=\${$var:-}"
pick="$SEMSWS_GPU_INDICES"
if [ -n "$site" ] && [ -n "$pick" ]; then
    pick=$(printf '%s\n' "$site" | awk -F, -v idx="$SEMSWS_GPU_INDICES" '
        { n = split(idx, I, ","); out = "";
          for (i = 1; i <= n; i++) {
              if (I[i] + 1 > NF) { print "gpu_select: index " I[i] " but only " NF " GPU(s) in " $0 > "/dev/stderr"; exit 1 }
              out = out (i > 1 ? "," : "") $(I[i] + 1) }
          print out }') || exit 1
fi
if [ -n "$pick" ]; then
    export "$var=$pick"
    [ "$var" = ROCR_VISIBLE_DEVICES ] && export HIP_VISIBLE_DEVICES="$pick"
fi
exec "$@"

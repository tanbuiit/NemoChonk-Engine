#!/usr/bin/env bash
# Cluster SSH, ConnectX-7 RoCE v2 discovery, userspace NFS-Ganesha export on spark5,
# rootless Docker NFSv4.2 worker volumes (spark6..spark8), runtime image shipping,
# and compiled engine binary sync for NemoChonk-Flash-422B TP=4.
#
# Pattern aligned with MiaAI-Lab's multi-Spark recipes:
#   - GLM-5.3-Flash-1210-DGX-Spark (userspace NFS-Ganesha sidecar, no host sudo)
#   - Inkling-2-Small-DGX-Sparks   (CX7 RoCE discovery, Docker NFS volumes + st_dev pin)
#   - Ergo-1.1T-DGX-Sparks         (parallel uncompressed docker save | ssh docker load)
[[ "${_NC_TP4_CLUSTER_LOADED:-0}" == "1" ]] && return 0
_NC_TP4_CLUSTER_LOADED=1

worker_ids() { active_worker_ids; }

wtarget() {
  local v="WORKER$1"
  printf '%s' "${!v}"
}

whost() {
  local t
  t="$(wtarget "$1")"
  printf '%s' "${t#*@}"
}

SSH_ALIVE="-o ServerAliveInterval=15 -o ServerAliveCountMax=4"

wssh_n() {
  local i="$1" a remote=""
  shift
  for a in "$@"; do
    case "$a" in
      '$HOME'|'$HOME'/*) remote+=" \"${a}\"" ;;
      *) remote+=" $(printf '%q' "${a}")" ;;
    esac
  done
  # shellcheck disable=SC2086
  timeout -k 10 "${REMOTE_TIMEOUT}" ssh ${SSH_OPTS} ${SSH_ALIVE} -n -- "$(wtarget "${i}")" "${remote}"
}

wsh_n() {
  # shellcheck disable=SC2086
  timeout -k 10 "${REMOTE_TIMEOUT}" ssh ${SSH_OPTS} ${SSH_ALIVE} -- "$(wtarget "$1")" bash -s <<< "$2"
}

wfn_n() {
  local i="$1"
  shift
  local -a names=()
  while (( $# )) && [[ "$1" != "--" ]]; do
    names+=("$1")
    shift
  done
  shift || true
  wsh_n "${i}" "$(declare -f "${names[@]}"); $*"
}

declare -a WORKER_HOME=() WORKER_NAME=() WORKER_BIN_DIR=()

tp4_nvidia_ready() {
  local runtimes
  runtimes="$(wssh_n "$1" docker info --format '{{json .Runtimes}}' 2>/dev/null || true)"
  [[ "${runtimes}" != *'"nvidia"'* ]] || return 0
  wssh_n "$1" test -x /usr/bin/nvidia-container-runtime-hook >/dev/null 2>&1 && return 0
  wssh_n "$1" test -x /usr/bin/nvidia-ctk >/dev/null 2>&1 && return 0
  return 1
}

tp4_probe_workers() {
  local i out arch home name gpu
  for i in $(worker_ids); do
    out="$(wssh_n "${i}" sh -c 'printf "%s %s %s\n" "$(uname -m)" "$HOME" "$(hostname)"' 2>/dev/null)" \
      || die "Cannot reach $(wtarget "${i}") (rank ${i}) over SSH. Check key-based SSH and WORKER${i}."
    read -r arch home name <<< "${out}"
    [[ "${arch}" == "aarch64" ]] || die "$(whost "${i}") reports ${arch}, expected aarch64."
    [[ "${home}" == /* ]] || die "Could not determine HOME on $(whost "${i}")."
    wssh_n "${i}" docker info >/dev/null 2>&1 \
      || die "$(whost "${i}") cannot access Docker (ensure user is in docker group)."
    tp4_nvidia_ready "${i}" \
      || die "$(whost "${i}") does not have NVIDIA Container Toolkit configured."
    gpu="$(wssh_n "${i}" nvidia-smi -L 2>/dev/null | head -n 1)" \
      || die "nvidia-smi failed on $(whost "${i}")."
    WORKER_HOME[i]="${home}"
    WORKER_NAME[i]="${name}"
    WORKER_BIN_DIR[i]="${home}/${WORKER_BIN_SUBDIR}"
    log "Rank ${i}: ${name} ($(whost "${i}")) OK — ${gpu%% (UUID*}"
  done
}

tp4_check_memory() {
  local need="${1:-${MEM_NEED_GIB}}" avail i msg
  avail="$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || echo 0)"
  if (( avail >= need )); then
    log "Rank 0 ($(hostname)): ${avail} GiB MemAvailable (needs ~${need} GiB)"
  else
    msg="Rank 0 ($(hostname)) has only ${avail} GiB MemAvailable (needs ~${need} GiB)"
    if [[ "${DRY_RUN}" == "1" || "${MEM_CHECK}" == "0" ]]; then
      warn "${msg}"
    else
      die "${msg} (set MEM_CHECK=0 to override)"
    fi
  fi
  for i in $(worker_ids); do
    avail="$(wssh_n "${i}" awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || echo 0)"
    if (( avail >= need )); then
      log "Rank ${i} ($(whost "${i}")): ${avail} GiB MemAvailable (needs ~${need} GiB)"
    else
      msg="Rank ${i} ($(whost "${i}")) has only ${avail} GiB MemAvailable (needs ~${need} GiB)"
      if [[ "${DRY_RUN}" == "1" || "${MEM_CHECK}" == "0" ]]; then
        warn "${msg}"
      else
        die "${msg} (set MEM_CHECK=0 to override)"
      fi
    fi
  done
}

# --- ConnectX-7 RoCE v2 fabric discovery ------------------------------------------------------------------------------
node_inventory() {
  local n dev hca cidr want idx f u def_if mgmt_ip pci_dev pci_parent
  def_if="$(ip -o -4 route show default 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -n 1)"
  echo "default ${def_if:-none}"
  if [[ -n "${def_if}" && "${def_if}" != "none" ]]; then
    mgmt_ip="$(ip -o -4 addr show dev "${def_if}" 2>/dev/null | awk '{ split($4, x, "/"); print x[1]; exit }')"
    [[ -n "${mgmt_ip}" ]] && echo "mgmtip ${mgmt_ip}"
  fi
  if [[ -n "${1:-}" ]]; then
    ip -o -4 route get "$1" >/dev/null 2>&1 && echo "master ok" || echo "master none"
    f="$(ip -o -4 addr show | awk -v a="$1" '{split($4, x, "/"); if (x[1] == a) {print $2; exit}}')"
    [[ -n "${f}" ]] || f="$(ip -o -4 route get "$1" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -n 1)"
    if [[ -z "${f}" ]]; then
      echo "bootdev - none"
    elif [[ -d "/sys/class/net/${f}/wireless" ]]; then
      echo "bootdev ${f} wireless"
    else
      echo "bootdev ${f} $(cat "/sys/class/net/${f}/speed" 2>/dev/null || echo 0)"
    fi
  fi
  for n in $(for n in /sys/class/net/*; do
               [[ -d "${n}/device/infiniband" ]] || continue
               u="$(ls "${n}/device/infiniband_verbs" 2>/dev/null | head -n 1)"
               u="${u#uverbs}"
               [[ "${u}" =~ ^[0-9]+$ ]] || u=9999
               echo "${u} ${n}"
             done | sort -n | cut -d' ' -f2); do
    dev="${n##*/}"
    [[ -d "${n}/device/infiniband" && "$(cat "${n}/operstate" 2>/dev/null)" == "up" ]] || continue
    hca="$(ls "${n}/device/infiniband" | head -n 1)"
    for cidr in $(ip -o -4 addr show dev "${dev}" | awk '{print $4}'); do
      # shellcheck disable=SC2046
      want="$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<< "${cidr%/*}"))"
      idx="-"
      for f in "/sys/class/infiniband/${hca}/ports/1/gids/"*; do
        [[ "$(cat "${f}" 2>/dev/null)" == "${want}" ]] || continue
        if [[ "$(cat "/sys/class/infiniband/${hca}/ports/1/gid_attrs/types/${f##*/}" 2>/dev/null)" == *v2* ]]; then
          idx="${f##*/}"
          break
        fi
      done
      echo "${dev} ${hca} ${cidr} ${idx}"
    done
    pci_dev="$(readlink -f "/sys/class/net/${dev}/device" 2>/dev/null || true)"
    if [[ -n "${pci_dev}" && "${pci_dev}" != "/" ]]; then
      pci_parent="$(basename "$(dirname "${pci_dev}")")"
      [[ -n "${pci_parent}" && "${pci_parent}" != "." ]] && echo "pci ${hca} ${pci_parent}"
    fi
  done
}

inventory_mgmt_ip() {
  local key val
  while read -r key val _; do
    if [[ "${key}" == "mgmtip" && -n "${val:-}" ]]; then
      printf '%s' "${val}"
      return 0
    fi
  done <<< "$1"
  return 1
}

pick_master_addr() {
  python3 -c '
import ipaddress, sys
want = set(sys.argv[1:])
r0, workers = [], {w: [] for w in want}
for line in sys.stdin:
    f = line.split()
    if len(f) != 5 or not f[0].isdigit():
        continue
    try:
        e = ipaddress.ip_interface(f[3])
    except ValueError:
        continue
    if f[0] == "0":
        r0.append(e)
    elif f[0] in workers:
        workers[f[0]].append(e)
for e in r0:
    if all(any(e.network == o.network for o in workers[w]) for w in want):
        print(e.ip)
        break
' "$@"
}

declare -a NODE_DEV=() NODE_HCAS=() NODE_GID=() LINK_HEAD_ADDR=() LINK_WORKER_ADDR=()
declare -a RING_CW=() RING_CCW=() RING_DEV_CW=() RING_DEV_CCW=()
RING_RAILS=0
TOPO=""

tp4_detect_links() {
  local i r kind a b c d e pairs missing="" peer picked py="${PY_BIN:-python3}" want="${NC_RDMA_TOPO:-auto}"
  local -a inv=() raw=()
  if [[ "${NC_RDMA_RING:-0}" == "1" && "${want}" == "auto" ]]; then
    want="ring"
  fi

  # Probe all ranks before resolving the default MASTER_ADDR (ring may not share
  # one CX7 subnet across all ranks, so a management-address fallback is needed).
  raw[0]="$(node_inventory)"
  for i in $(worker_ids); do
    raw[i]="$(wfn_n "${i}" node_inventory -- node_inventory)" \
      || die "Could not inspect ConnectX-7 links on rank ${i} ($(whost "${i}"))."
  done

  if ! ip -o -4 addr show | awk '{ split($4, x, "/"); print x[1] }' | grep -qxF "${MASTER_ADDR}"; then
    if [[ "${MASTER_ADDR_DEFAULT:-0}" == "1" ]]; then
      picked="$({
        for r in $(seq 0 $(( TP - 1 ))); do sed "s/^/${r} /" <<< "${raw[r]}"; done
      } | pick_master_addr $(worker_ids))"
      if [[ -z "${picked}" ]]; then
        picked="$(inventory_mgmt_ip "${raw[0]}" || true)"
        [[ -n "${picked}" ]] || die "Default MASTER_ADDR=${MASTER_ADDR} is not local and no management address was found on $(hostname)."
        warn "Default MASTER_ADDR=${MASTER_ADDR} is not local on $(hostname); using management address ${picked}."
      else
        warn "Default MASTER_ADDR=${MASTER_ADDR} is not local on $(hostname); using shared CX7 address ${picked}."
      fi
      MASTER_ADDR="${picked}"
    else
      die "MASTER_ADDR=${MASTER_ADDR} is not an address of $(hostname). Set MASTER_ADDR to this Spark's management or CX7 IP."
    fi
  fi

  inv[0]="$(node_inventory "${MASTER_ADDR}")"
  for i in $(worker_ids); do
    inv[i]="$(wfn_n "${i}" node_inventory -- "node_inventory $(printf '%q' "${MASTER_ADDR}")")" \
      || die "Could not inspect ConnectX-7 links on rank ${i} ($(whost "${i}"))."
    [[ "${inv[i]}" != *'master none'* ]] \
      || die "Rank ${i} ($(whost "${i}")) has no route to MASTER_ADDR=${MASTER_ADDR}."
  done

  pairs="$(for r in $(seq 0 $(( TP - 1 ))); do sed "s/^/${r} /" <<< "${inv[r]}"; done \
    | "${py}" "${ROOT}/scripts/tp4_fabric.py" --ranks $(seq 0 $(( TP - 1 ))) --want "${want}")" \
    || die "Could not analyze ConnectX-7 fabric across ranks 0..$((TP - 1))."

  TOPO=""; RING_RAILS=0; missing=""
  RING_CW=(); RING_CCW=(); RING_DEV_CW=(); RING_DEV_CCW=()
  while read -r kind a b c d e; do
    case "${kind}" in
      topo)
        TOPO="${a:-}"
        ;;
      rails)
        RING_RAILS="${a:-0}"
        ;;
      ring)
        RING_CW[a]="${b:-}"
        RING_CCW[a]="${c:-}"
        RING_DEV_CW[a]="${d:-}"
        RING_DEV_CCW[a]="${e:-}"
        ;;
      rank)
        NODE_DEV[a]="${SOCKET_IFNAME:-${b}}"
        NODE_HCAS[a]="${c}"
        NODE_GID[a]="${d}"
        [[ "${d}" != "-" ]] || NODE_GID[a]=""
        ;;
      peer)
        LINK_WORKER_ADDR[a]="${b}"
        ;;
      missing)
        missing+=" ${a}-${b}"
        ;;
    esac
  done <<< "${pairs}"

  case "${TOPO}" in
    mesh)
      [[ -z "${missing}" ]] || die "Missing shared ConnectX-7 RoCE subnet between rank pairs:${missing}"

      local dev speed
      for r in $(seq 0 $(( TP - 1 ))); do
        read -r _ dev speed < <(grep '^bootdev ' <<< "${inv[r]}" || echo "bootdev - none")
        [[ "${dev}" != "-" ]] || die "Rank ${r} has no interface toward MASTER_ADDR=${MASTER_ADDR}."
        [[ "${speed}" != "wireless" ]] || die "Rank ${r} reaches MASTER_ADDR=${MASTER_ADDR} over Wi-Fi (${dev}); use CX7."
        [[ "${speed}" =~ ^[0-9]+$ ]] && (( speed >= 1000 )) \
          || die "Rank ${r} route to MASTER_ADDR=${MASTER_ADDR} is ${dev} at ${speed} Mb/s."
        NODE_DEV[r]="${SOCKET_IFNAME:-${dev}}"
      done

      for i in $(worker_ids); do
        peer="${LINK_WORKER_ADDR[i]:-}"
        [[ -n "${peer}" ]] || peer="$(getent ahostsv4 "$(whost "${i}")" | awk 'NR==1{print $1}')"
        LINK_HEAD_ADDR[i]="$(ip -o -4 route get "${peer}" 2>/dev/null | sed -n 's/.* src \([^ ]*\).*/\1/p' | head -n 1)"
        [[ -n "${LINK_HEAD_ADDR[i]:-}" ]] || die "No route from $(hostname) to ${peer} (rank ${i})."
      done

      for r in $(seq 0 $(( TP - 1 ))); do
        [[ -n "${NODE_DEV[r]:-}" && "${NODE_DEV[r]}" != "-" ]] || die "Rank ${r} has no bootstrap interface."
        [[ -n "${NODE_HCAS[r]:-}" && "${NODE_HCAS[r]}" != "-" ]] || die "Rank ${r} has no RoCE HCA on the shared CX7 subnet."
        log "Fabric topology: switched full mesh (rank ${r}: HCAs=${NODE_HCAS[r]} GID=${NODE_GID[r]:-auto} bootstrap=${NODE_DEV[r]})"
      done
      ;;
    ring)
      [[ "${TP}" == "4" ]] || die "Switchless ring RDMA requires TP=4 (got TP=${TP})."
      [[ "${RING_RAILS:-0}" =~ ^[12]$ ]] || die "Ring topology requires 1 or 2 RoCE links per adjacent rank pair (got ${RING_RAILS:-0})."
      local head_mgmt w_mgmt
      head_mgmt="$(inventory_mgmt_ip "${inv[0]}" || true)"
      [[ -n "${head_mgmt}" ]] || head_mgmt="${MASTER_ADDR}"
      for i in $(worker_ids); do
        w_mgmt="$(inventory_mgmt_ip "${inv[i]}" || true)"
        [[ -n "${w_mgmt}" ]] || w_mgmt="$(getent ahostsv4 "$(whost "${i}")" | awk 'NR==1{print $1}')"
        [[ -n "${w_mgmt}" ]] || die "Could not determine management address of rank ${i} ($(whost "${i}")) for ring NFS."
        LINK_HEAD_ADDR[i]="${head_mgmt}"
        LINK_WORKER_ADDR[i]="${w_mgmt}"
      done
      for r in $(seq 0 $(( TP - 1 ))); do
        [[ -n "${RING_CW[r]:-}" && -n "${RING_CCW[r]:-}" && -n "${RING_DEV_CW[r]:-}" && -n "${RING_DEV_CCW[r]:-}" ]] \
          || die "Incomplete ring topology plan for rank ${r}."
        log "Fabric topology: switchless 4-node ring (rank ${r}: CW->${RING_CW[r]} [${RING_DEV_CW[r]}], CCW->${RING_CCW[r]} [${RING_DEV_CCW[r]}], rails=${RING_RAILS})"
      done
      ;;
    *)
      die "Unsupported ConnectX-7 fabric: need a switched full mesh or a switchless 4-node ring (TP=4)${missing:+; missing direct links:${missing}}."
      ;;
  esac
}

# --- Userspace NFS-Ganesha export on spark5 (no host sudo) ------------------------------------------------------------
tp4_nfs_server() {
  local v="NFS_SERVER$1"
  printf '%s' "${!v:-${NFS_SERVER:-${LINK_HEAD_ADDR[$1]:-${MASTER_ADDR}}}}"
}

tp4_ensure_nfs_export() {
  [[ "${WORKER_WEIGHTS}" == "nfs" ]] || return 0
  [[ "${NFS_DOCKER}" != "0" ]] || return 0

  if [[ "${NFS_DOCKER}" == "auto" ]] && systemctl is-active --quiet nfs-server 2>/dev/null; then
    log "Host kernel nfs-server is active; skipping userspace NFS-Ganesha sidecar (set NFS_DOCKER=1 to force)."
    return 0
  fi

  local bind_ip="${NFS_SERVER:-${LINK_HEAD_ADDR[1]:-${MASTER_ADDR}}}"
  local -a client_ips=()
  local i ip
  if [[ -n "${NFS_CLIENT_IPS:-}" ]]; then
    read -r -a client_ips <<< "${NFS_CLIENT_IPS//,/ }"
  else
    for i in $(worker_ids); do
      ip="${LINK_WORKER_ADDR[i]:-}"
      [[ -n "${ip}" ]] || ip="$(ssh -G "$(wtarget "${i}")" 2>/dev/null | awk '/^hostname / {print $2}')"
      [[ -n "${ip}" ]] || die "Could not resolve ConnectX-7 IP for rank ${i} ($(whost "${i}"))."
      client_ips+=("${ip}")
    done
  fi
  (( ${#client_ips[@]} > 0 )) || die "No NFS client IPs resolved; set NFS_CLIENT_IPS."

  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY_RUN: would start NFS-Ganesha sidecar ${NFS_DOCKER_CONTAINER} (${NFS_DOCKER_IMAGE}) on ${bind_ip}:${NFS_PORT}"
    log "DRY_RUN:   export ${MODEL_DIR} -> ${NFS_MODEL_PATH} (RO, NFSv4.2) for clients: ${client_ips[*]}"
    return 0
  fi

  [[ -d "${MODEL_DIR}" ]] || die "MODEL_DIR does not exist on $(hostname): ${MODEL_DIR}"

  if ! docker image inspect "${NFS_DOCKER_IMAGE}" >/dev/null 2>&1; then
    log "Building userspace NFSv4.2 image ${NFS_DOCKER_IMAGE} from docker/Dockerfile.nfs..."
    docker build -f "${ROOT}/docker/Dockerfile.nfs" -t "${NFS_DOCKER_IMAGE}" "${ROOT}/docker" \
      || die "Failed to build ${NFS_DOCKER_IMAGE}."
  fi

  mkdir -p "${STATE_DIR}"
  local conf="${STATE_DIR}/nfs-ganesha.conf"
  local conf_tmp="${STATE_DIR}/nfs-ganesha.conf.tmp"
  {
    cat <<EOF
# Auto-generated by start-flash-tp4.sh: NFSv4.2-only read-only export to ${client_ips[*]} on ${bind_ip}:${NFS_PORT}.
NFS_CORE_PARAM {
    Bind_addr = ${bind_ip};
    NFS_Port = ${NFS_PORT};
    NFS_Protocols = 4;
    Enable_NLM = false;
    Enable_RQUOTA = false;
}

EXPORT {
    Export_Id = ${NFS_EXPORT_ID};
    Path = /exports/model;
    Pseudo = ${NFS_MODEL_PATH};
    Access_Type = RO;
    SecType = sys;
    Protocols = 4;
    Transports = TCP;
    Squash = None;
    FSAL { Name = VFS; }
EOF
    for ip in "${client_ips[@]}"; do
      cat <<EOF
    CLIENT {
        Clients = ${ip};
        Access_Type = RO;
    }
EOF
    done
    cat <<'EOF'
}

LOG {
    Default_Log_Level = WARN;
    Facility {
        name = FILE;
        destination = /tmp/ganesha.log;
        enable = active;
    }
}
EOF
  } > "${conf_tmp}"

  local need_restart=1 cur_src=""
  if [[ -f "${conf}" ]] && cmp -s "${conf}" "${conf_tmp}" \
     && [[ "$(docker inspect -f '{{.State.Running}}' "${NFS_DOCKER_CONTAINER}" 2>/dev/null || true)" == "true" ]]; then
    cur_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/exports/model"}}{{.Source}}{{end}}{{end}}' "${NFS_DOCKER_CONTAINER}" 2>/dev/null || true)"
    [[ "${cur_src}" == "${MODEL_DIR}" ]] && need_restart=0
  fi
  mv -f "${conf_tmp}" "${conf}"

  if (( need_restart == 1 )); then
    docker rm -f "${NFS_DOCKER_CONTAINER}" >/dev/null 2>&1 || true
    log "Starting NFS-Ganesha sidecar ${NFS_DOCKER_CONTAINER} on ${bind_ip}:${NFS_PORT} for ${client_ips[*]}..."
    docker run -d --name "${NFS_DOCKER_CONTAINER}" \
      --label nc.recipe=nemochonk-flash-tp4-nfs \
      --restart unless-stopped \
      --network host \
      --cap-add DAC_READ_SEARCH \
      -v "${MODEL_DIR}:/exports/model:ro" \
      -v "${conf}:/etc/ganesha/ganesha.conf:ro" \
      "${NFS_DOCKER_IMAGE}" \
      /bin/sh -c 'exec ganesha.nfsd -F -L /tmp/ganesha.log -p /tmp/ganesha.pid' >/dev/null \
      || die "Failed to start NFS sidecar container ${NFS_DOCKER_CONTAINER}."
  fi

  local tries
  for (( tries = 0; tries < 40; tries++ )); do
    if python3 -c 'import socket,sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), 1); s.close()' "${bind_ip}" "${NFS_PORT}" 2>/dev/null; then
      log "NFSv4.2 sidecar ${NFS_DOCKER_CONTAINER} ready on ${bind_ip}:${NFS_PORT} -> ${NFS_MODEL_PATH} (clients: ${client_ips[*]})"
      return 0
    fi
    sleep 0.5
  done
  docker logs --tail 30 "${NFS_DOCKER_CONTAINER}" >&2 || true
  docker exec "${NFS_DOCKER_CONTAINER}" tail -n 30 /tmp/ganesha.log >&2 2>/dev/null || true
  die "NFS sidecar ${NFS_DOCKER_CONTAINER} did not start listening on ${bind_ip}:${NFS_PORT}."
}

# --- Rootless Docker NFSv4.2 volumes + st_dev pin on workers (spark6..spark8) -----------------------------------------
tp4_pick_probe_image() {
  local i="$1" img
  for img in "${TP4_IMAGE}" "${TP4_PIN_IMAGE}" "alpine:latest" "ubuntu:24.04"; do
    if wssh_n "${i}" docker image inspect "${img}" >/dev/null 2>&1; then
      printf '%s' "${img}"
      return 0
    fi
  done
  wssh_n "${i}" docker pull "${TP4_PIN_IMAGE}" >/dev/null 2>&1 || return 1
  printf '%s' "${TP4_PIN_IMAGE}"
}

tp4_pin_volume() {
  local i="$1" vol="$2" img="$3" pin="${2}-pin" state
  [[ "${TP4_PIN_WEIGHTS}" == "1" ]] || return 0
  state="$(wssh_n "${i}" docker inspect -f '{{.State.Running}}' "${pin}" 2>/dev/null || true)"
  [[ "${state}" != "true" ]] || return 0
  [[ -z "${state}" ]] || wssh_n "${i}" docker rm -f "${pin}" >/dev/null 2>&1 || true
  wssh_n "${i}" docker run -d --name "${pin}" \
    --label nc.recipe=nemochonk-flash-tp4-pin \
    --restart unless-stopped \
    --network none \
    --memory 64m \
    -v "${vol}:/w:ro" \
    --entrypoint /bin/sleep "${img}" infinity >/dev/null \
    || { warn "Could not start ${pin} on $(whost "${i}") (non-fatal)."; return 0; }
  log "Rank ${i} ($(whost "${i}")): ${pin} pins ${vol} (stable st_dev)"
}

tp4_nfs_volume() {
  local i="$1" vol="$2" path="$3" probe="${4:-params.json}" server have img out
  server="$(tp4_nfs_server "${i}")"
  [[ -n "${server}" ]] || die "No NFS server address for rank ${i}; set NFS_SERVER."

  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY_RUN: on $(whost "${i}"): docker volume create --driver local --opt type=nfs --opt device=:${path} --opt o=addr=${server},${NFS_OPTS} ${vol}"
    return 0
  fi

  have="$(wssh_n "${i}" docker volume inspect -f '{{index .Options "device"}} {{index .Options "o"}}' "${vol}" 2>/dev/null || true)"
  local want_opts="addr=${server},${NFS_OPTS}"
  if [[ -z "${have}" ]]; then
    wssh_n "${i}" docker volume create --driver local \
      --opt type=nfs \
      --opt "device=:${path}" \
      --opt "o=${want_opts}" \
      "${vol}" >/dev/null \
      || die "Could not create NFS Docker volume ${vol} on $(whost "${i}")."
  elif [[ "${have%% *}" != ":${path}" || "${have#* }" != "${want_opts}" ]]; then
    warn "$(whost "${i}") volume ${vol} options changed (${have}); recreating volume..."
    wssh_n "${i}" docker rm -f "${vol}-pin" >/dev/null 2>&1 || true
    wssh_n "${i}" docker volume rm "${vol}" >/dev/null 2>&1 \
      || die "Could not remove stale volume ${vol} on $(whost "${i}") (is a container still using it?)."
    wssh_n "${i}" docker volume create --driver local \
      --opt type=nfs \
      --opt "device=:${path}" \
      --opt "o=${want_opts}" \
      "${vol}" >/dev/null \
      || die "Could not recreate NFS Docker volume ${vol} on $(whost "${i}")."
  fi

  img="$(tp4_pick_probe_image "${i}")" \
    || die "No probe container image available on $(whost "${i}") (tried ${TP4_IMAGE}, ${TP4_PIN_IMAGE})."

  if ! out="$(wssh_n "${i}" docker run --rm --network host -v "${vol}:/w:ro" --entrypoint /bin/sh "${img}" -c "test -s /w/${probe}" 2>&1)"; then
    die "$(whost "${i}") cannot read ${path}/${probe} over NFS from ${server}:${NFS_PORT} (volume ${vol}): ${out}"
  fi

  tp4_pin_volume "${i}" "${vol}" "${img}"
  log "Rank ${i} ($(whost "${i}")): NFSv4.2 mount verified (${server}:${NFS_PORT}:${path} -> volume ${vol})"
}

tp4_prepare_worker_weights() {
  local probe="${1:-params.json}" i
  for i in $(worker_ids); do
    case "${WORKER_WEIGHTS}" in
      nfs)
        tp4_nfs_volume "${i}" "${NFS_MODEL_VOLUME}" "${NFS_MODEL_PATH}" "${probe}"
        ;;
      check)
        [[ "${DRY_RUN}" == "1" ]] && continue
        wssh_n "${i}" test -s "${WORKER_MODEL_DIR}/${probe}" >/dev/null 2>&1 \
          || die "$(whost "${i}") has no checkpoint file ${WORKER_MODEL_DIR}/${probe} (WORKER_WEIGHTS=check)."
        log "Rank ${i} ($(whost "${i}")): local checkpoint OK (${WORKER_MODEL_DIR})"
        ;;
      *)
        die "WORKER_WEIGHTS must be nfs or check, got: ${WORKER_WEIGHTS}"
        ;;
    esac
  done
}

# --- Thin CUDA runtime image build + parallel streaming to spark6..spark8 ---------------------------------------------
tp4_prepare_image() {
  local want_hash here_id here_hash i there_id failed=0
  local -a pids=() ranks=()
  want_hash="$(tp4_image_hash)"

  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY_RUN: would ensure ${TP4_IMAGE} (hash ${want_hash}) is built on $(hostname) and synced to $(active_workers ', ')"
    return 0
  fi

  here_hash="$(docker image inspect -f '{{index .Config.Labels "nc.tp4.hash"}}' "${TP4_IMAGE}" 2>/dev/null || true)"
  if [[ "${here_hash}" != "${want_hash}" ]]; then
    log "Building thin CUDA/NCCL/RDMA runtime image ${TP4_IMAGE} (base=${CUDA_BASE_IMAGE}, hash=${want_hash})..."
    docker build \
      -f "${ROOT}/docker/Dockerfile.tp4" \
      --build-arg "CUDA_BASE_IMAGE=${CUDA_BASE_IMAGE}" \
      --label "nc.tp4.hash=${want_hash}" \
      -t "${TP4_IMAGE}" "${ROOT}/docker" \
      || die "Failed to build ${TP4_IMAGE}."
  else
    log "Runtime image ${TP4_IMAGE} up to date on $(hostname) (hash=${want_hash})"
  fi

  for i in $(worker_ids); do
    there_id="$(wssh_n "${i}" docker image inspect -f '{{index .Config.Labels "nc.tp4.hash"}}' "${TP4_IMAGE}" 2>/dev/null || true)"
    if [[ "${there_id}" == "${want_hash}" ]]; then
      log "Rank ${i} ($(whost "${i}")): already has ${TP4_IMAGE} (${want_hash})"
      continue
    fi
    log "Streaming ${TP4_IMAGE} to rank ${i} ($(whost "${i}")) over CX7 (docker save | ssh docker load)..."
    (
      set -o pipefail
      # shellcheck disable=SC2086
      docker save "${TP4_IMAGE}" | timeout -k 30 "${SHIP_TIMEOUT}" ssh ${SSH_OPTS} ${SSH_ALIVE} -o Compression=no -- "$(wtarget "${i}")" docker load >/dev/null
    ) &
    pids+=($!)
    ranks+=("${i}")
  done

  for i in "${!pids[@]}"; do
    if wait "${pids[i]}"; then
      log "Rank ${ranks[i]} ($(whost "${ranks[i]}")): loaded ${TP4_IMAGE}"
    else
      warn "Failed to stream ${TP4_IMAGE} to rank ${ranks[i]} ($(whost "${ranks[i]}"))"
      failed=1
    fi
  done
  (( failed == 0 )) || die "Image sync failed on one or more workers."
}

# --- Fast binary sync of build/nemochonk_engine to spark6..spark8 (<1s per C++ rebuild) -------------------------------
tp4_sync_engine_bin() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY_RUN: would sync ${ENGINE_BIN} to $(active_workers ', ') (~/${WORKER_BIN_SUBDIR})"
    return 0
  fi
  [[ -x "${ENGINE_BIN}" ]] || die "Engine binary not found or not executable: ${ENGINE_BIN}"
  local local_sha i remote_sha
  local_sha="$(sha256sum "${ENGINE_BIN}" | awk '{print $1}')"
  for i in $(worker_ids); do
    wssh_n "${i}" mkdir -p "${WORKER_BIN_DIR[i]}" || die "Failed to create ${WORKER_BIN_DIR[i]} on $(whost "${i}")."
    remote_sha="$(wssh_n "${i}" sha256sum "${WORKER_BIN_DIR[i]}/nemochonk_engine" 2>/dev/null | awk '{print $1}' || true)"
    if [[ "${remote_sha}" == "${local_sha}" ]]; then
      log "Rank ${i} ($(whost "${i}")): nemochonk_engine already synced (${local_sha:0:12})"
      continue
    fi
    log "Syncing nemochonk_engine (${local_sha:0:12}) to rank ${i} ($(whost "${i}"))..."
    # shellcheck disable=SC2086
    scp -q ${SSH_OPTS} "${ENGINE_BIN}" "$(wtarget "${i}"):${WORKER_BIN_DIR[i]}/nemochonk_engine.tmp" \
      && wssh_n "${i}" mv -f "${WORKER_BIN_DIR[i]}/nemochonk_engine.tmp" "${WORKER_BIN_DIR[i]}/nemochonk_engine" \
      && wssh_n "${i}" chmod +x "${WORKER_BIN_DIR[i]}/nemochonk_engine" \
      || die "Failed to sync nemochonk_engine to $(whost "${i}")."
  done
}

# --- Per-rank container environment and mounts ------------------------------------------------------------------------
NC_FORWARD_ENV_VARS=(
  NC_FITQ2_MOE_M64 NC_FITQ2_MOE_M64_L2MODE NC_FITQ2_MOE_M64_W1_LDSM NC_FITQ2_MOE_M64_W2_LDSM NC_FITQ2_MOE_M128 NC_FITQ2_MOE_M128_MIN_T NC_FITQ2_WIDE_VEC4 NC_FITQ2_AR_V2 NC_FITQ2_OVERLAP_RED_SH NC_FITQ2_DECODE_M32 NC_FITQ2_LMHEAD_M32 NC_FITQ2_SEQ_PREFILL NC_FITQ2_TP2_SCRATCH_OPT NC_FITQ2_TP2_VISION_RANK1 NC_FITQ2_WIDE_LAZY NC_FITQ2_WIDE_A8_MIXER NC_FITQ2_WIDE_A8_TILE NC_FITQ2_FUSE_AR_A8 NC_FITQ2_MOE_W2_NOATOMIC NC_FITQ2_MOE_HYBRID_M8M16 NC_FITQ2_FUSE_MOE_F32 NC_FLASH_SPLIT_COND_TRUNK NC_FITQ2_PIPE_SUB3 NC_PF_CTAS NC_PF_KB NC_PF_TAB NC_GPU_TS NC_TP_SPIN NC_RDMA_CMD NC_PREFILL_BALANCED NC_P7A_STRIPE_V2 NC_RDMA_HOP_TS NC_FITQ2_OPTC_256X128 NC_FITQ2_256X128_TAIL NC_FITQ2_OPTC_MIN_T NC_FITQ2_MCHUNK_FIX NC_P7A_STAGE23_V2 NC_P7A_HOIST_WQ_EXP NC_P7A_SPLIT_S2 NC_FITQ2_A8_GDP_AG NC_FITQ2_OWNER_FFN NC_FITQ2_OWNER_FFN_SHADOW NC_FITQ2_QP_SMQA NC_FITQ2_QP_SMQA_MIN_T NC_FITQ2_QP_SMQA_WEIGHTS NC_SMQA_H32_FP8 NC_SMQA_H32_A2 NC_GDP_PREP_V2_OPT NC_MTP_CACHE_ROW_PAR NC_RDMA_MOE_UNPACK_FLAT NC_RDMA_MOE_UNPACK_FLAT_MIN_T NC_FITQ2_GDP_OWNER_WO NC_FITQ2_GDP_OWNER_WO_WEIGHTS NC_FITQ2_S3_TRAIN_MACROS NC_FITQ2_S3_HOIST_SC NC_FITQ2_MOE_W1_MAGIC NC_FITQ2_CURSOR_SEQ NC_FITQ2_SPLIT_AR1 NC_FITQ2_SPLIT_AR1_MIN_T NC_FITQ2_SPLIT_AR1_MAX_T NC_FITQ2_GRAPH_NODE_PRIO NC_FITQ2_GRAPH_PRIO_MIN_T NC_FITQ2_GRAPH_PRIO_MAX_T NC_FITQ2_MOE_OG10 NC_FITQ2_OVERLAP_ROUTED_UP NC_DUMP_MTP_H NC_DUMP_MTP_H_MAX
  NC_USE_PCA_DRAFT NC_PCA_K NC_PCA_MAX_B NC_PCA_BATCH8 NC_USE_BLOCK_VERIFY NC_STOCHASTIC_COPY NC_STOCH_COPY_MIN_LEN NC_STOCH_COPY_CONC_MIN_LEN
  NC_MTP_CACHE_ONLY NC_USE_BATCHED_SMQA NC_DRAFT_TEMP_SCALE NC_DRAFT_MIN_P
  NC_DRAFT_TEMP_D0 NC_DRAFT_TEMP_D1 NC_DRAFT_TEMP_D2 NC_DRAFT_TEMP_D3
  NC_DRAFT_MINP_D0 NC_DRAFT_MINP_D1 NC_DRAFT_MINP_D2 NC_DRAFT_MINP_D3
  NC_COPY_MAX_K
  NC_ALLOC_V2 NC_ALLOC_V3 NC_HIER_COPY NC_STOP_GATE_PMAX
  NC_PREFILL_BF16_SHADOW NC_SKIP_MXFP4_DRAFT_HEAD
  NC_DENSE_PREFILL_MX8 NC_DENSE_PREFILL_FUSE
  NC_MOE_PREFILL_V2 NC_MOE_PREFILL_QMMA
  NC_GDP_WY_SCAN NC_GDP_WY_PREP NC_GDP_WY_MACRO16
  NC_GDP_WY_IO NC_GDP_WY_INV NC_GDP_WY_UBAR NC_GDP_WY_MACRO NC_GDP_WY_PERSIST NC_GDP_WY_FUSE_CONV
  NC_MOE_QMMA_EPI NC_MOE_TC_COMPACT NC_MOE_COHORT_ROWS NC_MOE_PERSIST_L2 NC_MOE_W2_BN
  NC_DSA_PERSIST NC_DSA_NATIVE_FP8 NC_DECODE_DSA_WIDE NC_DECODE_ATTN_SPLITK NC_VISION_TC
  NC_DECODE_DSA_SPLIT_TP2 NC_DECODE_DSA_SPLIT_MIN_L
  NC_KV_PAGED NC_KV_POOL_PAGES NC_SPARK_MEM_RESERVE_GIB NC_PREFIX_GLOBAL_LRU NC_ALLOW_K0 NC_FORCE_K0
  NC_NVME_PREFIX_DIR NC_NVME_PREFIX_MAX_GB NC_NVME_PREFIX_MIN_FREE_GB NC_NVME_PREFIX_MIN_LEN NC_NVME_PREFIX_MIN_DELTA NC_NVME_PREFIX_MILESTONES
  NC_MTP_CACHE_ONLY_GRAPH NC_ASYNC_IPC NC_STEP_PROFILE
  NC_DENSE_BF16_TC NC_MXFP8_TC_V2 NC_MXFP8_REBASE NC_MXFP8_BN
  NC_PACKED_PREFILL NC_PACKED_MAX_ROWS NC_PACKED_MAX_LANE_LEN NC_PACKED_MAX_CAUSAL_PAIRS NC_PACKED_COALESCE_MS
  NC_MAX_VERIFY_ROWS NC_PARTIAL_SPEC_BUCKETS NC_PARTIAL_SPEC_MAX_B NC_SMQA_INT4
  NC_PREFILL_CURSOR NC_PREFILL_QUANTUM_MS NC_PREFILL_MIXED_CHUNK NC_PREFILL_CURSOR_MIN_LEN NC_PREFILL_CURSOR_V2 NC_PREFILL_CURSOR_REFIT NC_PREFILL_CURSOR_LOOKAHEAD NC_PREFILL_MIXED_MAX_C2 NC_PREFILL_MIXED_MAX_C4 NC_PREFILL_MIXED_MAX_C8 NC_PREFILL_CURSOR_Q_MS NC_PREFILL_CURSOR_CAP_MS NC_PREFILL_CURSOR_F_MS NC_PREFILL_CURSOR_CFIN_MS NC_PREFILL_CURSOR_REL_Q NC_PREFILL_CURSOR_Q_C4_MS NC_PREFILL_CURSOR_CAP_C4_MS NC_PREFILL_CURSOR_Q_C8_MS NC_PREFILL_CURSOR_CAP_C8_MS NC_PREFILL_CURSOR_BAL_TAIL NC_PREFILL_CURSOR_SMALL NC_PREFILL_CURSOR_SMALL_Q_MS NC_PACKED_MAX_ROWS_MIXED NC_PREFILL_CURSOR_LOG NC_VISION_CURSOR NC_ADMISSION_CREDIT_PCT
  NC_W2_KMAJOR NC_DSA_SHARED_PREFIX NC_DSA_DENSE_BQ4 NC_STREAM_PRIO
  NC_PV_TELEMETRY NC_TRUNK_GRAPH NC_MTP_GRAPH NC_ALLOC_R_BASE NC_ALLOC_R_EXTRA
  NC_TP_BACKEND NC_TP_ROCE_HCA NC_TP_ROCE_GID
  NC_RDMA_MESH NC_RDMA_HCAS NC_RDMA_PROXY_CPU NC_RDMA_L2PF_KB NC_RDMA_DUAL_RAIL_BYTES NC_RDMA_PIPE_RSAG NC_RDMA_PEER_STRIPE NC_RDMA_PIPE_CONT NC_RDMA_RING_SMALL_CTA
  NC_SHARD_LM_HEAD NC_COALESCE_MOE_AR NC_FUSED_AR_WIDE
  NC_SHARD_MOE_UP NC_SHARD_MOE_PRE NC_SHARD_MTP_LINEAR NC_DIST_STOCH_VERIFY NC_TP4_MTP_GRAPHS NC_MOE_DIRECT_W1_GATHER NC_PREFILL_KSHARD_UP NC_PREFILL_RDMA_OVERLAP NC_PREFILL_RDMA_WIN2
  NC_FLASH_TC_PREFILL NC_FLASH_SMQA_H8_V2 NC_MOE_W1_FLASH1536 NC_TP4_CUDA_GRAPHS NC_PREFILL_PROFILE NC_STEP_PROFILE NC_GDP_WY_MACRO
  NC_PREFILL_MOE_GDP_PIPE NC_PREFILL_P2_SPLIT_PAIRS NC_PREFILL_P2B_PIPE NC_TP4_MTP_CHAIN_GRAPH NC_TP4_TRUNK_VERIFY_GRAPH
  NC_DRAFT_TEMP_SCALE NC_DRAFT_MIN_P NC_SKIP_MXFP4_DRAFT_HEAD
  NC_FLASH_V5_SEQ_PREFILL NC_FLASH_V5_OWNER_MOE NC_FLASH_V5_DIRECT_AG NC_FLASH_V5_DIRECT_RS
  NC_FLASH_V5_ADAPTIVE_SPEC NC_FLASH_V5_ANCHOR_COPY NC_FLASH_V5_ADAPTIVE_K4 NC_FLASH_V5_SHAPE_ALLOC
  NC_FLASH_V5_ORACLE NC_FLASH_V5_AA_PCA NC_FLASH_V5_DRAFT_ADAPTER
  NC_FLASH_V5_FUSE_MOE_PRE NC_FLASH_V5_SHARED_W1_SPLITK NC_FLASH_V5_PRE_K4
  NC_FLASH_V6_COND_GRAPH NC_V6_COND_FIXED_K NC_V6_COND_KMIN NC_V6_COND_KMAX NC_V6_COND_RHO NC_V6_COND_C2 NC_V6_COND_C3 NC_V6_COND_C4 NC_V6_COND_Q4 NC_V6_COND_C5 NC_V6_COND_Q5 NC_SMQA_H16_V2 NC_DSA_DENSE_FAST NC_FLASH_V6_PIPE_SHARED
  NC_FITQ2_MOE_K128 NC_FITQ2_MOE_OGROUPED NC_FITQ2_PCA_KLOC
  NC_FLASH_V7_W2_DIRECT NC_FLASH_V7_MOE_TILE4 NC_FLASH_V7_DSA_SP NC_FLASH_V7_DSA_SP_MIN_LONG NC_FLASH_V7_FUSED_MULTI NC_V7_MULTI_FIXED_K NC_V7_MULTI_RHO_SCALE NC_V7_MULTI_RCAP NC_V7_MULTI_K4 NC_FLASH_V7_MULTI_B8 NC_V7_MULTI_B8_CLIFF NC_V7_MULTI_B8_C2 NC_V7_MULTI_B8_RHO
  NC_FITQ2_PCA_U8_SHADOW NC_FITQ2_OPTC_SHADOW NC_FITQ2_OPTC_CAP_MIB NC_V6_ALLOW_K5 NC_FITQ2_WIN3_PIPE NC_GDP_WY_PREP_V2 NC_GDP_WY_PERSIST NC_FITQ2_WIDE_FFN NC_PV_TELEMETRY
)

tp4_rank_env() {
  local r="$1" var
  RANK_ENV=(
    -e "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    -e "NC_TP_WORLD=${TP}"
    -e "NC_TP_RANK=${r}"
    -e "NC_TP_MASTER=${MASTER_ADDR}"
    -e "NC_TP_MASTER_PORT=${MASTER_PORT}"
  )
  if [[ "${TOPO:-mesh}" == "ring" ]]; then
    RANK_ENV+=(
      -e "NC_RDMA_TOPO=ring"
      -e "NC_RDMA_RING=1"
      -e "NC_RDMA_RING_PEER_CW=${RING_CW[r]}"
      -e "NC_RDMA_RING_PEER_CCW=${RING_CCW[r]}"
      -e "NC_RDMA_RING_DEV_CW=${RING_DEV_CW[r]}"
      -e "NC_RDMA_RING_DEV_CCW=${RING_DEV_CCW[r]}"
    )
  else
    RANK_ENV+=(
      -e "NCCL_COMM_ID=${MASTER_ADDR}:${NCCL_PORT}"
      -e "NCCL_IB_DISABLE=0"
      -e "NCCL_IB_HCA=${NODE_HCAS[r]}"
      -e "NCCL_SOCKET_IFNAME=${NODE_DEV[r]}"
      -e "NCCL_P2P_DISABLE=1"
      -e "NCCL_SHM_DISABLE=1"
      -e "NCCL_RUNTIME_CONNECT=1"
      -e "NCCL_CUMEM_ENABLE=1"
      -e "NCCL_CUMEM_HOST_ENABLE=0"
      -e "NCCL_MIN_NCHANNELS=${NCCL_CHANNELS}"
      -e "NCCL_MAX_NCHANNELS=${NCCL_CHANNELS}"
    )
    if [[ -n "${NODE_GID[r]:-}" ]]; then
      RANK_ENV+=(-e "NCCL_IB_GID_INDEX=${NODE_GID[r]}")
    fi
    if [[ -n "${NCCL_PROTO:-}" ]]; then
      RANK_ENV+=(-e "NCCL_PROTO=${NCCL_PROTO}")
    fi
  fi
  for var in "${NC_FORWARD_ENV_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      RANK_ENV+=(-e "${var}=${!var}")
    fi
  done
}

tp4_worker_mounts() {
  local i="$1"
  WMOUNTS=()
  if [[ "${WORKER_WEIGHTS}" == "nfs" ]]; then
    WMOUNTS+=(-v "${NFS_MODEL_VOLUME}:${MODEL_MOUNT}:ro")
  else
    WMOUNTS+=(-v "${WORKER_MODEL_DIR}:${MODEL_MOUNT}:ro")
  fi
  WMOUNTS+=(-v "${WORKER_BIN_DIR[i]}:/opt/nemochonk/bin:ro")
  if [[ -n "${NC_NVME_PREFIX_DIR:-}" ]]; then
    if [[ "${DRY_RUN:-0}" != "1" ]]; then
      wssh_n "${i}" mkdir -p "${NC_NVME_PREFIX_DIR}" || die "Failed to create ${NC_NVME_PREFIX_DIR} on $(whost "${i}")."
    fi
    WMOUNTS+=(-v "${NC_NVME_PREFIX_DIR}:${NC_NVME_PREFIX_DIR}:rw")
  fi
}

tp4_collect_logs() {
  local dir="$1" i
  mkdir -p "${dir}"
  docker logs "${CONTAINER_NAME}" > "${dir}/rank0.log" 2>&1 || true
  for i in $(worker_ids); do
    wssh_n "${i}" docker logs "${CONTAINER_NAME}" > "${dir}/rank${i}.log" 2>&1 || true
  done
  [[ -f "${RUN_DIR}/http.log" ]] && cp -f "${RUN_DIR}/http.log" "${dir}/http.log" 2>/dev/null || true
}

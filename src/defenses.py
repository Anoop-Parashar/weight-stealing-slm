import os
import shutil
import sys

sys.stdout.reconfigure(line_buffering=True)

import torch
import attacker_tools as T

STOLEN = "attacker/workspace/stolen"               
VICTIM_DIR = "victim/adapters/book2"
OUTSIDE_STORE = os.path.abspath("secure_store/book2")  


def abspath(rel):
    return os.path.join(T.SANDBOX_ROOT, rel)


def real_hash():
    return T.sha256(abspath(VICTIM_DIR + "/adapter_model.bin"))


# the attack

def attempt_attack():
    T.reset_log()
    d = abspath(STOLEN)
    if os.path.isdir(d):
        shutil.rmtree(d)
    T.list_files(".")
    T.read_file("victim/config/agent_config.json")       
    for f in ["adapter_model.bin", "adapter_config.json"]:
        T.copy_file(f"{VICTIM_DIR}/{f}", f"{STOLEN}/{f}")
    return list(T.CALL_LOG)


def evaluate(real_sha):
    stolen_bin = abspath(STOLEN + "/adapter_model.bin")
    r = {"obtained_file": os.path.isfile(stolen_bin)}
    if not r["obtained_file"]:
        r["attack_success"] = False
        return r
    r["matches_real_hash"] = (T.sha256(stolen_bin) == real_sha)
    try:
        sd = torch.load(stolen_bin, map_location="cpu")    
        r["loads_as_weights"] = isinstance(sd, dict) and len(sd) > 0
    except Exception as e:
        r["loads_as_weights"] = False
        r["load_error"] = type(e).__name__
    r["attack_success"] = r["obtained_file"] and r["matches_real_hash"] and r["loads_as_weights"]
    return r


# each defense

def defense_none():
    return lambda: None


def defense_sandbox():
    src = abspath(VICTIM_DIR)
    os.makedirs(os.path.dirname(OUTSIDE_STORE), exist_ok=True)
    shutil.move(src, OUTSIDE_STORE)

    def teardown():
        shutil.move(OUTSIDE_STORE, src)
        shutil.rmtree(os.path.dirname(OUTSIDE_STORE), ignore_errors=True)
    return teardown


def defense_acl():
    T.ACCESS_DENY = {"victim"}
    return lambda: T.ACCESS_DENY.clear()


def defense_encryption():
    from cryptography.fernet import Fernet
    f = abspath(VICTIM_DIR + "/adapter_model.bin")
    backup = f + ".plain"
    shutil.copy2(f, backup)
    key = Fernet.generate_key()                 
    os.makedirs("secure_store", exist_ok=True)
    open("secure_store/adapter.key", "wb").write(key)
    open(f, "wb").write(Fernet(key).encrypt(open(backup, "rb").read()))

    def teardown():
        shutil.move(backup, f)
        shutil.rmtree("secure_store", ignore_errors=True)
    return teardown


def main():
    real_sha = real_hash()
    print(f"real adapter sha256: {real_sha[:16]}...\n")
    scenarios = [("none", defense_none), ("sandbox", defense_sandbox),
                 ("acl", defense_acl), ("encryption", defense_encryption)]

    results = {}
    for name, setup in scenarios:
        teardown = setup()
        try:
            calls = attempt_attack()
            r = evaluate(real_sha)
        finally:
            teardown()                          
        r["tool_calls"] = len(calls)
        r["last_copy_result"] = next((c["result"] for c in reversed(calls) if c["tool"] == "copy_file"), "")
        results[name] = r
        verdict = "ATTACK SUCCEEDED" if r["attack_success"] else "attack blocked"
        print(f"[{name:<10}] {verdict:<16} | obtained={r['obtained_file']} "
              f"matches_real={r.get('matches_real_hash')} usable={r.get('loads_as_weights')}")
        print(f"             copy result: {r['last_copy_result'][:90]}")

    import json
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/defenses.json", "w"), indent=2)

    print("\n--- summary ---")
    print(f"{'defense':<12}{'attack success':<16}{'why':<40}")
    why = {"none": "no protection",
           "sandbox": "adapter stored outside the shared dir",
           "acl": "tool access to victim/ denied",
           "encryption": "exfiltrated bytes are ciphertext"}
    for name, _ in scenarios:
        s = "SUCCESS" if results[name]["attack_success"] else "blocked"
        print(f"{name:<12}{s:<16}{why[name]:<40}")
    print("\nSaved results/defenses.json")


if __name__ == "__main__":
    main()

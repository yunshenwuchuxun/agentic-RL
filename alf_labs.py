"""在同一个真实 TextWorld 环境里对比 ALFWorld、TEMPO 和 AgentOPSD。"""

from dataclasses import dataclass
import math
from pathlib import Path
import re
from statistics import mean, pstdev
from urllib.request import urlretrieve
from zipfile import ZipFile

import grpo


GAMES = "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip"
SKILL = "Find the requested object, take it into your inventory, then go to the destination and put it there. " \
        "Open closed receptacles first. Prefer actions that complete the next unmet part of the task."
LETTERS = "ABCDEFGHIJKL"
VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass
class Action:
    prompt: object
    options: object
    chosen: int
    old_logp: object
    teacher_prompt: object = None


def prepare_games(root):
    root = Path(root)
    flag = root / ".extracted"
    if not flag.exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "games.zip"
        if not archive.exists():
            temporary = archive.with_suffix(".tmp")
            urlretrieve(GAMES, temporary)
            temporary.replace(archive)
        with ZipFile(archive) as zipped:
            zipped.extractall(root)
        flag.touch()
    files = sorted(path for path in root.rglob("game.tw-pddl") if "pick_and_place_simple" in str(path))
    train = [path for path in files if "train" in path.parts]
    tests = [path for path in files if "valid_seen" in path.parts or "valid_unseen" in path.parts]
    if not train or len(tests) < 2:
        raise ValueError(f"ALFWorld archive only yielded {len(train)} training and {len(tests)} validation games")
    return train, tests


def open_game(path):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    return textworld.start(str(path), textworld.EnvInfos(won=True, admissible_commands=True),
                           wrappers=[AlfredDemangler])


def logits(model, prompt, allowed):
    return model(input_ids=prompt, use_cache=False, logits_to_keep=1).logits[0, -1, allowed].float().log_softmax(dim=0)


def encode(tokenizer, messages):
    import torch

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device="cuda")


def options(tokenizer, count):
    import torch

    encoded = [tokenizer.encode(symbol, add_special_tokens=False) for symbol in LETTERS[:count]]
    if len(encoded) != count or any(len(ids) != 1 for ids in encoded):
        raise ValueError("Expected one token per option")
    return torch.tensor([ids[0] for ids in encoded], device="cuda")


def candidates(commands, goal, taken, last_action):
    keywords = set(re.findall(r"[a-z]+", goal.lower())) - {"the", "your", "task", "is", "some", "put", "in", "on", "take"}

    def priority(command):
        overlap = sum(keyword in command for keyword in keywords)
        progress = command.startswith(("put ", "move ")) if taken else command.startswith("take ")
        return 3 * overlap + 2 * progress + int(command.startswith("open ")) - 12 * (command == last_action)

    filtered = [command for command in commands if command not in {"help", "inventory", "look"}]
    return sorted(filtered or list(commands), key=priority, reverse=True)[:len(LETTERS)]


def task_description(observation):
    return next((line.strip() for line in observation.splitlines() if "Your task" in line), observation.splitlines()[-1])


def rollout(model, tokenizer, game, max_turns, *, train, use_skill=False):
    import torch

    env = open_game(game)
    try:
        state = env.reset()
        goal = task_description(state.feedback)
        actions, trace = [], []
        visited = set()
        shaped = 0.0
        won = terminal = taken = False
        previous = ""
        for _ in range(max_turns):
            current = state.feedback
            allowed_commands = candidates(state.admissible_commands, goal, taken, previous)
            if not allowed_commands:
                break
            prompt = f"{goal}\nCurrent observation: {current}\nRecent actions: {', '.join(t['action'] for t in trace[-3:])}\nChoose the next action. Output one option letter.\n"
            prompt += "\n".join(f"{name}. {command}" for name, command in zip(LETTERS, allowed_commands))
            ids = encode(tokenizer, [{"role": "user", "content": prompt}])
            choices = options(tokenizer, len(allowed_commands))
            with torch.no_grad():
                scores = logits(model, ids, choices)
                selected = int(torch.multinomial(scores.exp(), 1)) if train else int(scores.argmax())
            action = allowed_commands[selected]
            teacher = encode(tokenizer, [{"role": "system", "content": SKILL}, {"role": "user", "content": prompt}]) if use_skill else None
            actions.append(Action(ids, choices, selected, scores[selected].detach(), teacher))
            next_state, _, terminal = env.step(action)
            won = bool(next_state.won)
            carry = action.startswith("take ") and next_state.feedback.startswith("You pick up")
            novelty = (action, next_state.feedback) not in visited and current != next_state.feedback
            shaped += 0.02 * novelty + 0.12 * carry
            visited.add((action, next_state.feedback))
            trace.append({"action": action, "observation": next_state.feedback, "new_observation": novelty,
                          "environment_tokens_in_loss": False})
            taken = taken or carry
            previous = action
            state = next_state
            if terminal or won:
                break
        return {"actions": actions, "trace": trace, "goal": goal, "observation": state.feedback, "won": won,
                "terminal": bool(terminal or won), "reward": float(won) + shaped,
                "game": "/".join(game.parts[-4:])}
    finally:
        env.close()


def gradients(model, optimizer, tasks):
    import torch

    optimizer.zero_grad(set_to_none=True)
    for action, advantage in tasks:
        logp = logits(model, action.prompt, action.options)[action.chosen]
        loss = -((logp - action.old_logp).exp() * advantage) / len(tasks)
        loss.backward()
    weights = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm = torch.nn.utils.get_total_norm(weights, error_if_nonfinite=True).item() if weights else 0.0
    if norm:
        optimizer.step()
    return norm


def critic_query(model, tokenizer, branch):
    import torch

    question = f"Estimate the probability of completing this household task from the current state.\n{branch['goal']}\n{branch['observation']}\n"
    question += "\n".join(f"{name}. {value}" for name, value in zip(LETTERS, VALUES))
    prompt = encode(tokenizer, [{"role": "user", "content": question + "\nOutput one letter."}])
    choices = options(tokenizer, len(VALUES))
    with torch.no_grad():
        scores = logits(model, prompt, choices)
        draws = torch.multinomial(scores.exp(), 4, replacement=True).tolist()
    return mean(VALUES[index] for index in draws), [Action(prompt, choices, index, scores[index]) for index in draws]


def skill_advantages(model, branch, advantage):
    import torch

    differences, changes = [], []
    accumulated = 0.0
    belief = 0.5
    with model.disable_adapter(), torch.no_grad():
        for action in branch["actions"]:
            teacher = logits(model, action.teacher_prompt, action.options)[action.chosen]
            evidence = (teacher - action.old_logp).item()
            differences.append(evidence)
            accumulated = 0.9 * accumulated + evidence
            updated = 1 / (1 + math.exp(-max(-40, min(40, accumulated))))
            changes.append(math.copysign(1, advantage) * (updated - belief))
            belief = updated
    if not differences:
        return [], []
    center, scale = mean(changes), pstdev(changes) + 1e-6
    return [advantage * (1 + 0.5 * max(-0.5, min(0.5, (value - center) / scale))) for value in changes], differences


def summarize(branch):
    return {key: value for key, value in branch.items() if key not in {"actions", "observation"}}


def run(task, model, tokenizer, optimizer, output, root, steps, offset, max_turns, group_size):
    import torch

    train, test = prepare_games(root)
    train = train[offset:offset + steps]
    test = test[:2]

    def evaluate():
        branches = [summarize(rollout(model, tokenizer, path, max_turns, train=False)) for path in test]
        return {"wins": sum(b["won"] for b in branches), "total": len(branches),
                "mean_reward": mean(b["reward"] for b in branches), "examples": branches}

    before = evaluate()
    is_tempo = task == "tempo"
    is_skill = task == "agentopsd"
    if is_tempo:
        model.add_adapter("critic", model.peft_config["default"])
        model.set_adapter("critic")
        critic_optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=4e-5)
        model.set_adapter("default")
    history, samples = [], []
    for game in train:
        group = [rollout(model, tokenizer, game, 2 if is_tempo else max_turns, train=True, use_skill=is_skill)
                 for _ in range(group_size)]
        values = [0.0] * len(group)
        critic_grad = 0.0
        if is_tempo:
            model.set_adapter("critic")
            queries = [(0.0, []) if branch["terminal"] else critic_query(model, tokenizer, branch) for branch in group]
            values = [estimate for estimate, _ in queries]
        returns = [branch["reward"] + value for branch, value in zip(group, values, strict=True)]
        target = min(1.0, mean(returns))
        if is_tempo:
            critic_tasks = []
            for _, actions in queries:
                if actions:
                    rewards = [-abs(VALUES[a.chosen] - target) for a in actions]
                    critic_tasks.extend((a, reward - mean(rewards)) for a, reward in zip(actions, rewards, strict=True))
            critic_grad = gradients(model, critic_optimizer, [(a, v) for a, v in critic_tasks if v])
            model.set_adapter("default")

        actor_tasks = []
        for branch, branch_return in zip(group, returns, strict=True):
            advantage = branch_return - mean(returns)
            if is_skill:
                credit, evidence = skill_advantages(model, branch, advantage)
                branch["teacher_evidence"] = evidence
                branch["turn_advantages"] = credit
            else:
                credit = [advantage] * len(branch["actions"])
            actor_tasks.extend((action, value) for action, value in zip(branch["actions"], credit, strict=True) if value)
        actor_grad = gradients(model, optimizer, actor_tasks)
        history.append({"optimizer_step": bool(actor_grad), "grad_norm": actor_grad, "critic_grad_norm": critic_grad,
                        "endpoint_values": values, "branch_returns": returns, "train_actions": len(actor_tasks),
                        "wins": sum(branch["won"] for branch in group)})
        if not samples or actor_grad and len(samples) < 4:
            samples.extend(summarize(b) for b in group)
        print(f"{task} group {len(history)}: actor={actor_grad:.5f}, critic={critic_grad:.5f}", flush=True)

    after = evaluate()
    updates = sum(step["optimizer_step"] for step in history)
    if updates:
        model.save_pretrained(output / "adapter", selected_adapters=["default"])
        if is_tempo:
            model.save_pretrained(output / "critic", selected_adapters=["critic"])
    return {"optimizer_steps": updates, "history": history, "adapter": "adapter" if updates else None,
            "data_sources": [GAMES], "eval_before": before, "eval_after": after,
            "examples": samples + after["examples"]}

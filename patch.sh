python3 - << 'EOF'
import ast, os, shutil, py_compile

p = "utils/utils.py" if os.path.exists("utils/utils.py") else "src/utils/utils.py"
shutil.copy2(p, p + ".orig")

src = open(p).read()
tree = ast.parse(src)
lines = src.splitlines(keepends=True)

target = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "save_checkpoint")
start = target.lineno - 1
end = start + 1
while end < len(lines) and (lines[end].startswith((" ", "\t")) or lines[end].strip() == ""):
    end += 1

new_fn = '''def save_checkpoint(epoch, model, optimizer, loss, jobs_dir):
    raw_model = model.module if hasattr(model, "module") else model
    best_path = os.path.join(jobs_dir, "best_checkpoint.pth.tar")
    if not hasattr(save_checkpoint, "best_loss"):
        if os.path.exists(best_path):
            try:
                save_checkpoint.best_loss = torch.load(best_path, map_location="cpu").get("loss", float("inf"))
            except Exception:
                save_checkpoint.best_loss = float("inf")
        else:
            save_checkpoint.best_loss = float("inf")

    is_best = loss < save_checkpoint.best_loss
    if is_best:
        save_checkpoint.best_loss = loss

    state = {
        "epoch": epoch,
        "loss": loss,
        "best_loss": save_checkpoint.best_loss,
        "model": raw_model,
        "optimizer": optimizer,
    }
    torch.save(state, os.path.join(jobs_dir, "last_checkpoint.pth.tar"))
    if is_best:
        best_state = {k: v for k, v in state.items() if k != "optimizer"}
        torch.save(best_state, best_path)
'''

open(p, "w").write("".join(lines[:start]) + new_fn + "\n" + "".join(lines[end:]))
py_compile.compile(p, doraise=True)
print("OK: Đã cập nhật save_checkpoint và kiểm tra cú pháp thành công!")
EOF

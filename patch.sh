python3 -c '
import re

p = "src/utils/utils.py"
src = open(p).read()

pattern = r"def save_checkpoint\([^\)]+\):(?:\n(?:    .*|\s*#.*|\s*))+"
assert re.search(pattern, src), "Không tìm thấy save_checkpoint trong src/utils/utils.py"

new_fn = """def save_checkpoint(epoch, model, optimizer, loss, jobs_dir):
    raw_model = model.module if hasattr(model, "module") else model
    state = {
        "epoch": epoch,
        "loss": loss,
        "model": raw_model,
        "optimizer": optimizer,
    }
    torch.save(state, os.path.join(jobs_dir, "last_checkpoint.pth.tar"))
    best_loss = getattr(save_checkpoint, "best_loss", float("inf"))
    if loss < best_loss:
        save_checkpoint.best_loss = loss
        best_state = {k: v for k, v in state.items() if k != "optimizer"}
        torch.save(best_state, os.path.join(jobs_dir, "best_checkpoint.pth.tar"))
"""

open(p, "w").write(re.sub(pattern, new_fn, src, count=1))
print("Đã cập nhật save_checkpoint (5 tham số) thành công!")
'

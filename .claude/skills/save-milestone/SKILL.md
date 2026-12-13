---
name: save-milestone
description: Save progress on ThermalSim. Use after finishing a milestone, before a risky change, or when the user asks to save or to stop for the session.
---

# Save a milestone

1. Run the tests (see the verify-app skill). If something fails and you are
   saving anyway, say so in the commit message ("WIP: ...").
2. Update `PROGRESS.md`: tick finished items. Under "Start here next session"
   write what is unfinished, the known cause of any failure, and the command
   to reproduce it. Write it for someone who has not seen this conversation.
3. Update `README.md` if what the app can or cannot do has changed.
4. Commit, then snapshot:

```powershell
$env:Path += ";C:\Program Files\Git\cmd"
git status --short          # check before adding
git add <files>
git commit -m "<what changed>"
.\checkpoint.ps1 <short-name>
```

Do not push anywhere unless the user asks.

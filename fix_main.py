"""Include the method section and its macros in paper_v4/main.tex (idempotent)."""
p = 'C:/Projects/PhaseChainCameraReady/paper_v4/main.tex'
s = open(p, 'rb').read().decode('utf-8').replace('\r\n', '\n')
if '\\input{numbers_repair}' not in s:
    s = s.replace('\\input{numbers}\n', '\\input{numbers}\n\\input{numbers_repair}\n')
if '\\input{method_draft}' not in s:
    s = s.replace('\\input{results_draft}\n', '\\input{results_draft}\n\\input{method_draft}\n')
open(p, 'wb').write(s.encode('utf-8'))
print([l for l in s.split('\n') if 'input{' in l])

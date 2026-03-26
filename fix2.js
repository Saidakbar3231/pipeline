const fs = require('fs');
let content = fs.readFileSync('templates/index.html', 'utf8');
content = content.replace("let _state_last_jsonl_for_aug = \"\";", "var _state_last_jsonl_for_aug = \"\";");
fs.writeFileSync('templates/index.html', content);

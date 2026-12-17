const fs=require('node:fs')
const read=name=>fs.readFileSync(__dirname+'/src/'+name,'utf8')
const scripts=['sdk.js','simulator.js'].map(read).concat(['window.lunamicaTransport=createSimulator()',read('app.js')])
fs.writeFileSync(__dirname+'/Lunamica.html',read('index.html').replace(/<script src="sdk.js">[\s\S]*<\/script>/,()=>scripts.map(s=>'<script>\n'+s+'\n</script>').join('\n')))

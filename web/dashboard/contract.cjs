const assert = require('node:assert/strict')
const {createLunamica,httpTransport} = require('./src/sdk.js')
const {createSimulator} = require('./src/simulator.js')
const server = require('./server.cjs')()
async function test(client) {
  const a = await client.command('reset',{capacity:128})
  assert.equal(a.version,1)
  assert(a.metrics.ane.percent>0 && a.metrics.ane.percent<=100)
  assert.equal(a.metrics.ane.percent,a.metrics.ane.busyMs/10)
  assert.deepEqual(a.metrics.ane,a.diagnostics.ane)
  assert.equal(a.simulation,true)
  a.slots[0].name='mutated'
  assert.equal((await client.state()).slots[0].name,'Hermes')
  const moe=await client.activity(1)
  assert.equal(moe.layers.length,40)
  assert(moe.layers.every(row=>new Set(row).size===8&&row.every(i=>i>=0&&i<256)))
  assert.equal((await client.activity(2)).kind,'dense')
  const spec={name:'Private slot',m:1,ctx:'32K',limit:1,mode:'GPU'}
  assert.equal((await client.estimate(spec)).cost,7)
  const id=(await client.command('save',spec)).selected
  assert.equal((await client.command('load',{id})).slots.at(-1).live,true)
  assert(!(JSON.stringify((await client.state()).diagnostics).includes(spec.name)))
  await client.command('traffic',{enabled:false})
  await client.command('send',{id})
  await client.command('unload',{id})
  assert.equal((await client.command('remove',{id})).slots.length,3)
  await assert.rejects(client.activity(id))
  await assert.rejects(client.command('save',{...spec,limit:0}))
  await client.command('reset',{capacity:16})
  const bad=await client.command('load',{id:1})
  assert.equal(bad.metrics.ane.percent,0)
  assert.equal(bad.problem,'MEMORY_BUDGET')
  assert.equal(bad.slots[0].live,false)
  assert.equal(bad.events[0].level,'ERROR')
  assert(bad.diagnostics.checks.some(([name,warn])=>name==='載入預算'&&warn))
}
async function main(){
  await test(createLunamica(createSimulator()))
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
  const base='http://127.0.0.1:'+server.address().port
  try{
    await test(createLunamica(httpTransport(base+'/api/v1')))
    assert.equal((await fetch(base+'/simulator.js')).status,404)
    assert.equal((await fetch(base+'/api/v1/state',{headers:{Origin:'https://example.org'}})).status,403)
    console.log('PASS  v1 · offline + HTTP + isolation')
  }finally{server.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})

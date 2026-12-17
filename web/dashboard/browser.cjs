const {
    webkit
  } = require('playwright'),
  assert = require('assert');
(async () => {
  const b = await webkit.launch({
    executablePath: process.env.PW_EXE
  });
  const srv = require('./server.cjs')();
  await new Promise(r => srv.listen(0, '127.0.0.1', r));
  const base = 'http://127.0.0.1:' + srv.address().port;
  try {
    for (let url of ['file://' + __dirname + '/Lunamica.html', base]) {
      let p = await b.newPage({
          viewport: {
            width: 1440,
            height: 1050
          }
        }),
        errors = [];
      p.on('pageerror', e => errors.push(String(e)));
      p.on('dialog', d => d.accept());
      p.setDefaultTimeout(2200);
      await p.goto(url);
      await p.waitForSelector('.slot');
      let click = x => p.locator(x).click(),
        v = x => p.locator(x).innerText();
      assert((await v('#aneNow')).endsWith('%'))
      await p.evaluate(()=>showANE(null))
      assert.equal(await v('#aneNow'),'—')
      await p.evaluate(()=>showANE(data.metrics.ane))
      await click('#freeze');
      await click('#map');
      console.log(await v('#detail'));
      await click('.slot:nth-child(2)');
      assert((await v('#view')).includes('Dense'));
      await click('#send');
      await click('#toggle');
      await p.waitForFunction(() => document.querySelector('#toggle').textContent === '載入');
      await click('#toggle');
      await p.waitForFunction(() => document.querySelector('#toggle').textContent === '卸載');
      await click('main .primary');
      await click('form .primary');
      await p.waitForSelector('.slot:nth-child(4)');
      assert.equal(await p.locator('.slot').count(), 4);
      await click('.actions button:first-child');
      await click('#remove');
      await p.waitForSelector('dialog', {
        state: 'hidden'
      });
      await click('#load');
      await p.waitForFunction(()=>document.querySelector('#load').textContent==='模擬併發');
      await click('#load');
      await p.waitForFunction(()=>document.querySelector('#load').textContent==='停止併發');
      await p.selectOption('#host', {
        index: 1
      });
      await p.waitForSelector('.slot:nth-child(2).current');
      assert.equal(await v('#aneNow'),'0.0%');
      await click('.slot:first-child');
      await click('#toggle');
      await p.waitForSelector('#checks:visible');
      assert((await v('#checks')).includes('尚缺'));
      let [d] = await Promise.all([p.waitForEvent('download'), click('#diag button:last-child')]);
      const report=JSON.parse(require('fs').readFileSync(await d.path(),'utf8'))
      assert(report.simulation && report.slots.every(s=>!('name' in s)))
      assert(!('events' in report))
      console.log(d.suggestedFilename());
      await click('nav button:first-child');
      await p.selectOption('#level', 'ERROR');
      assert((await v('#lines')).includes('不足'));
      await p.selectOption('#host', {
        index: 0
      });
      for (let width of [1440, 900, 390, 320]) {
        await p.setViewportSize({
          width,
          height: 850
        });
        console.log(width, await p.evaluate(() => document.body.scrollWidth));
        assert.equal(width, await p.evaluate(() => document.body.scrollWidth));
      }
      console.log(errors);
      assert(!errors.length);
      await p.close();
    }
    const alt = await b.newPage();
    await alt.goto(base + '/example');
    await alt.waitForSelector('text=Hermes');
    console.log('OK alternate UI');
  } finally {
    srv.close();
    await b.close();
  }
})();

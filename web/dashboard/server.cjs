const http = require('node:http');
const fs = require('node:fs');
const {
  createSimulator
} = require('./src/simulator.js');
function server() {
  const api = createSimulator();
  const files = {
    '/': 'index.html',
    '/sdk.js': 'sdk.js',
    '/app.js': 'app.js',
    '/example': 'example.html'
  };
  const endpoints = {
    'GET /api/v1/state': 'state',
    'GET /api/v1/activity': 'activity',
    'POST /api/v1/command': 'command',
    'POST /api/v1/estimate': 'estimate'
  };
  return http.createServer(async (req, res) => {
    const host = '127.0.0.1:' + req.socket.localPort;
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    const fail = (code, error) => {
      res.statusCode = code;
      res.end(JSON.stringify({
        error
      }));
    };
    try {
      if (req.headers.host !== host || req.headers.origin && req.headers.origin !== 'http://' + host) return fail(403, '僅限本機同源');
      const u = new URL(req.url, 'http://' + host);
      if (req.method === 'GET' && Object.hasOwn(files, u.pathname)) {
        const path = files[u.pathname];
        const body = fs.readFileSync(__dirname + '/src/' + path);
        res.setHeader('Content-Type', path.endsWith('.html') ? 'text/html; charset=utf-8' : 'text/javascript; charset=utf-8');
        return res.end(body);
      }
      const method = endpoints[req.method + ' ' + u.pathname];
      if (!method) return fail(404, '找不到路由');
      let args = {
        id: Number(u.searchParams.get('id'))
      };
      if (req.method === 'POST') {
        if (req.headers['content-type']?.split(';')[0] !== 'application/json') return fail(415, '需要 JSON');
        let body = '';
        req.setEncoding('utf8');
        for await (const chunk of req) {
          body += chunk;
          if (Buffer.byteLength(body) > 8192) return fail(413, '內容過大');
        }
        args = JSON.parse(body);
        if (!args || typeof args !== 'object' || Array.isArray(args)) return fail(400, '需要物件');
      }
      res.end(JSON.stringify(await api(method, args)));
    } catch (e) {
      fail(400, e instanceof SyntaxError ? '無效 JSON' : e.message);
    }
  });
}
module.exports = server;
if (require.main === module) {
  const app = server();
  app.listen(Number(process.env.PORT || 18471), '127.0.0.1', () => console.log('Lunamica demo http://127.0.0.1:' + app.address().port));
}

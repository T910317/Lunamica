// Browser and Node. The client has no dependency on a view or an inference engine.
function createLunamica(transport) {
  return Object.freeze({
    state: () => transport('state', {}),
    activity: id => transport('activity', {id}),
    estimate: config => transport('estimate', config),
    command: (action, args = {}) => transport('command', {...args, action})
  })
}
function httpTransport(base = '/api/v1', request = fetch) {
  return async (method, data) => {
    const read = method === 'state' || method === 'activity'
    const url = base + '/' + method + (method === 'activity' ? '?id=' + encodeURIComponent(data.id) : '')
    const response = await request(url, {
      method: read ? 'GET' : 'POST',
      headers: {'Content-Type':'application/json'},
      body: read ? undefined : JSON.stringify(data),
      signal: AbortSignal.timeout(5000),
      cache: 'no-store'
    })
    const result = await response.json()
    if (!response.ok) throw new Error(result.error || 'HTTP ' + response.status)
    return result
  }
}
if (typeof module !== 'undefined') module.exports = {createLunamica, httpTransport}

import zlib as _z

_DICT = (
    b'{"timestamp":,"level":"","service":"","message":"","host":"","status":,"duration":,"method":"","path":"","user_id":,"request_id":"","trace_id":"","span_id":"","error":"","code":,"name":"","value":,"type":"","event":"","device_id":"","sensor":"","temperature":,"humidity":,"pressure":,"battery":,"voltage":,"signal":,"latitude":,"longitude":,"cpu":,"memory":,"disk":,"network":,"ip":"","port":,"version":"","region":"","zone":"","cluster":"","namespace":"","pod":"","container":"","image":"","action":"","result":"","source":"","destination":,"bytes":,"size":,"count":,"id":,"key":"","data":"","payload":"",'
    b'"INFO","DEBUG","WARNING","WARN","ERROR","CRITICAL","TRACE","FATAL","true","false","null","GET","POST","PUT","DELETE","PATCH","HEAD","OPTIONS","200","201","204","400","401","403","404","500","502","503",'
    b'{ "timestamp": , "level": "", "service": "", "message": "", "host": "", "status": , "duration": , "method": "", "path": "", "user_id": , "request_id": "", "error": "", "code": , "name": "", "value": , "type": "", "event": "", "id": , "key": "", "data": "", '
    b'"timestamp":"2024-01-01T00:00:00.000Z","level":"INFO","message":"",'
    b'"timestamp":1704067200,"level":"INFO","service":"service","message":"message","host":"host","status":200,"duration_ms":0,'
    b'0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
    b'{"timestamp":0,"level":"INFO","message":"ok","status":200}'
    b'\n{"timestamp":'
)

_EMPTY = b'\x03\x00'

try:
    _z.compress(b'', 1, -15, b'')
    _zc = _z.compress
except Exception:
    _zc = None

try:
    _z.decompress(_EMPTY, -15, b'')
    _zd = _z.decompress
except Exception:
    try:
        _z.decompress(_EMPTY, wbits=-15, zdict=b'')
        _zd = _z.decompress
    except Exception:
        _zd = None

def compress(data: bytes) -> bytes:
    if not data:
        return _EMPTY
    if _zc is not None:
        return _zc(data, 1, -15, _DICT)
    co = _z.compressobj(1, _z.DEFLATED, -15, 7, 0, _DICT)
    return co.compress(data) + co.flush()

def decompress(blob: bytes) -> bytes:
    if not blob or blob == _EMPTY:
        return b''
    if _zd is not None:
        try:
            return _zd(blob, -15, _DICT)
        except TypeError:
            return _zd(blob, wbits=-15, zdict=_DICT)
    return _z.decompressobj(-15, _DICT).decompress(blob)
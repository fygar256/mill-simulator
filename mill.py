#!/usr/bin/env python3
# mill.py -- Mill (belt machine) architecture simulator
#
# usage: python3 mill.py [-t] [-s] [-u] [-m member] [-c N] file.mill
#   -t         : 各命令実行後のベルトを stderr にトレース表示
#   -s         : 実行統計を stderr に表示
#   -u         : レイテンシを無視する (全 op の結果を発行した命令内でドロップ)
#   -m member  : メンバー (tin / copper / silver / gold)。既定は tin
#   -c N       : N サイクルを超えたら停止する (無限ループ対策)
#
# 構文
#   .data / .rodata / .code  セクション切替
#   label: .string "..."     NUL終端文字列 (.ascii は NUL なし)
#   label: .byte n, ...      .half / .word / .dword / .quad も同様
#   label: .float x, ...     .double も同様
#   .zero n / .align n       領域確保 / アライン
#   F("name");               関数定義
#   L("name");               関数内ラベル (EBB の入口)
#   op(args), op(args);      1命令 = ','区切りの op 群、';' で終端
#   // ...                   コメント
#
# オペランド: bN (ベルト参照), 整数, 浮動小数, 'c', ラベル[+-n], 関数名, "名前"
#
# 1命令は reader → op → call → pick → writer の5フェーズで実行される。
# 各フェーズはその時点のベルトを読み、結果はフェーズの終わりにドロップされる。
# 詳細は README.md を参照。
import argparse
import math
import operator
import re
import struct
import sys

# ---------------------------------------------------------------------------
# 構成
# ---------------------------------------------------------------------------

MEMBERS = {
    #          ベルト長  スクラッチパッド  ベクトル幅  スロット数
    'tin':    dict(belt=8,  scratch=128, vec=8,  exu=4, flow=4),
    'copper': dict(belt=8,  scratch=256, vec=16, exu=4, flow=4),
    'silver': dict(belt=16, scratch=256, vec=16, exu=6, flow=6),
    'gold':   dict(belt=32, scratch=512, vec=32, exu=8, flow=8),
}

MEM_SIZE = 0x100000         # 1MiB
NULL_PAGE = 0x100           # 0..0xff はアクセス禁止 (null ポインタ検出)
DATA_BASE = 0x100
FUNC_BASE = 0xF0000000      # 関数のコードアドレス (データメモリとは別空間)
MAX_DEPTH = 1000            # 呼び出しの最大深さ (spiller の容量)

WIDTH = {'b': 1, 'h': 2, 'w': 4, 'd': 8, 'q': 16}
WNAME = {v: k for k, v in WIDTH.items()}
FFMT = {2: '<e', 4: '<f', 8: '<d'}
PHASES = ('reader', 'op', 'call', 'pick', 'writer')

BELT_RE = re.compile(r'b(\d+)$')
WSPEC_RE = re.compile(r'([bhwdq])(v?)$')
IDENT_RE = re.compile(r'[A-Za-z_.$][\w.$]*$')
SYMOFF_RE = re.compile(r'([A-Za-z_.$][\w.$]*)\s*([+-])\s*(.+)$')
OP_RE = re.compile(r'([A-Za-z_]\w*)\s*(?:\((.*)\))?$', re.S)
LABEL_RE = re.compile(r'([A-Za-z_.$][\w.$]*)\s*:(.*)$')


class MillError(Exception):
    """アセンブル時・実行時のプログラムの誤り"""
    where = None


class Fault(MillError):
    """ハードウェア例外 (NaR の消費、保護違反など)"""


class Halt(Exception):
    """exit による終了"""
    def __init__(self, code):
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------------------
# オペランド (メタデータ付きの値)
# ---------------------------------------------------------------------------

class NaR:
    """Not a Result: 投機的に計算された失敗値。消費されるまで例外にならない"""
    __slots__ = ('kind',)

    def __init__(self, kind):
        self.kind = kind

    def __repr__(self):
        return f'NaR({self.kind})'


class MNone:
    """None: 値が無いことを表すメタデータ。演算に伝播し、store では無視される"""
    def __repr__(self):
        return 'None'


NONE = MNone()


def meta(xs):
    """None / NaR が含まれていればそれを返す (None が優先)"""
    nar = None
    for x in xs:
        if x is NONE:
            return NONE
        if nar is None and isinstance(x, NaR):
            nar = x
    return nar


def mask(w):
    return (1 << 8 * w) - 1


def sx(a, w):
    """w バイトの値 a を符号付きとして解釈する"""
    return a - (1 << 8 * w) if a >> (8 * w - 1) else a


def srange(w, signed):
    if signed:
        return -(1 << (8 * w - 1)), (1 << (8 * w - 1)) - 1
    return 0, mask(w)


def fwidth(w):
    if w not in FFMT:
        raise MillError(f'no binary float of width {WNAME[w]}')
    return w


def fdec(a, w):
    return struct.unpack(FFMT[w], a.to_bytes(w, 'little'))[0]


def fenc(f, w):
    try:
        b = struct.pack(FFMT[w], f)
    except OverflowError:
        b = struct.pack(FFMT[w], math.copysign(math.inf, f))
    return int.from_bytes(b, 'little')


def fstr(bits, w):
    """浮動小数を往復できる最短の10進表記にする"""
    f = fdec(bits, w)
    if w == 8 or math.isnan(f) or math.isinf(f):
        return repr(f)
    for p in range(1, 18):
        s = '%.*g' % (p, f)
        if fenc(float(s), w) == bits:
            break
    return s if any(c in s for c in '.en') else s + '.0'


class Val:
    """ベルト上のオペランド。幅・スカラ/ベクトル・レーンごとの NaR/None を持つ"""
    __slots__ = ('w', 'lanes', 'vec')

    def __init__(self, w, lanes, vec=False):
        self.w, self.lanes, self.vec = w, list(lanes), vec

    @property
    def x(self):
        return self.lanes[0]

    def __repr__(self):
        wn = WNAME[self.w]
        if self.vec:
            return '<' + ','.join(map(str, self.lanes)) + '>' + wn
        e = self.x
        return f'{e}{wn}' if isinstance(e, int) else repr(e)


def lanewise(fn, vals, wout=None):
    """レーンごとに fn を適用する。NaR / None はそのまま伝播する"""
    wo = wout or vals[0].w
    out = []
    for xs in zip(*(v.lanes for v in vals)):
        m = meta(xs)
        if m is not None:
            out.append(m)
            continue
        r = fn(*xs)
        out.append(r if isinstance(r, NaR) else r & mask(wo))
    return Val(wo, out, vals[0].vec)


class Deferred:
    """遅延リタイアする結果 (load)。tag 付きなら pickup で受け取る"""
    __slots__ = ('delay', 'thunk', 'tag')

    def __init__(self, delay, thunk, tag=None):
        self.delay, self.thunk, self.tag = delay, thunk, tag


# ---------------------------------------------------------------------------
# 字句処理
# ---------------------------------------------------------------------------

def scan(s, on_char):
    """引用符の外側の文字だけ on_char(i, ch, depth) に渡す。True で打ち切り"""
    q, esc, depth = None, False, 0
    for i, ch in enumerate(s):
        if q:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == q:
                q = None
            continue
        if ch in '"\'':
            q = ch
            continue
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if on_char(i, ch, depth):
            return i
    return None


def strip_comment(line):
    i = scan(line, lambda i, ch, d: line.startswith('//', i))
    return line if i is None else line[:i]


def split_top(s, sep):
    """括弧と引用符の外側にある sep で分割する"""
    cuts = []
    scan(s, lambda i, ch, d: ch == sep and d == 0 and cuts.append(i))
    out, prev = [], 0
    for i in cuts + [len(s)]:
        out.append(s[prev:i].strip())
        prev = i + 1
    return [x for x in out if x]


def unescape(s):
    return s.encode().decode('unicode_escape').encode('latin-1')


def is_quoted(tok, q='"'):
    return len(tok) >= 2 and tok[0] == q and tok[-1] == q


def parse_op(text):
    m = OP_RE.match(text.strip())
    if not m:
        raise MillError(f'syntax error: {text}')
    return m.group(1), split_top(m.group(2) or '', ',')


def split_instrs(lines):
    """(行番号, テキスト) の列を ';' で命令に分割する"""
    out, cur, start = [], [], None
    for lineno, text in lines:
        cuts = []
        scan(text, lambda i, ch, d: ch == ';' and cuts.append(i))
        prev = 0
        for i in cuts + [None]:
            piece = text[prev:i]
            if piece.strip() and start is None:
                start = lineno
            cur.append(piece)
            if i is None:
                break
            s = ' '.join(cur).strip()
            if s:
                out.append((start, s))
            cur, start, prev = [], None, i + 1
    if ' '.join(cur).strip():
        raise MillError(f'{start}: missing ";"')
    return out


class Arg:
    """前処理済みの引数"""
    __slots__ = ('text', 'belt', 'imm', 'name', 'ws')

    def __init__(self, text):
        self.text = text
        self.belt = self.imm = self.name = self.ws = None

    def is_ws(self):
        return self.ws is not None and self.belt is None


class Op:
    __slots__ = ('name', 'args', 'spec', 'text')

    def __init__(self, name, args, spec, text):
        self.name, self.args, self.spec, self.text = name, args, spec, text


class Instr:
    __slots__ = ('line', 'ops', 'phase', 'extra')

    def __init__(self, line, ops):
        self.line, self.ops = line, ops
        self.phase = [[o for o in ops if o.spec.phase == p] for p in PHASES]
        nops = [o for o in ops if o.name == 'nop']
        n = sum(o.args[0].imm if o.args else 1 for o in nops)
        self.extra = max(n - 1, 0) if len(nops) == len(ops) else n


# ---------------------------------------------------------------------------
# op 定義
# ---------------------------------------------------------------------------

class Spec:
    __slots__ = ('phase', 'side', 'lat', 'nmin', 'nmax', 'fn', 'label', 'target')

    def __init__(self, phase, side, lat, nmin, nmax, fn, label=None, target=None):
        self.phase, self.side, self.lat = phase, side, lat
        self.nmin, self.nmax, self.fn = nmin, nmax, fn
        self.label, self.target = label, target    # ラベル / 呼び先の引数位置


OPS = {}


def reg(names, phase, side, lat, nmin, nmax, fn, **kw):
    for n in names.split():
        OPS[n] = Spec(phase, side, lat, nmin, nmax, fn, **kw)


def defop(names, phase, side, lat, nmin, nmax=-1, **kw):
    def deco(fn):
        reg(names, phase, side, lat, nmin, nmin if nmax == -1 else nmax, fn, **kw)
        return fn
    return deco


# --- 整数演算 ---------------------------------------------------------------

def ibin(spec, wide=False):
    def fn(m, fr, o):
        a, b = m.unify(m.operands(fr, o.args))
        w = a.w
        if wide and w == 16:
            raise MillError('cannot widen beyond q')
        r = lanewise(lambda x, y: spec(x, y, w), (a, b), 2 * w if wide else w)
        return m.split(r) if wide else [r]
    return fn


def ibin2(spec1, spec2):
    def fn(m, fr, o):
        a, b = m.unify(m.operands(fr, o.args))
        w = a.w
        return [lanewise(lambda x, y: spec1(x, y, w), (a, b)),
                lanewise(lambda x, y: spec2(x, y, w), (a, b))]
    return fn


def iun(spec):
    def fn(m, fr, o):
        a, = m.unify(m.operands(fr, o.args))
        return [lanewise(lambda x: spec(x, a.w), (a,))]
    return fn


def arith(f, signed, mode):
    """mode: s=飽和, x=例外(NaR), w=拡張"""
    def spec(a, b, w):
        if signed:
            a, b = sx(a, w), sx(b, w)
        r = f(a, b)
        if mode == 'w':
            return r
        lo, hi = srange(w, signed)
        if lo <= r <= hi:
            return r
        if mode == 's':
            return min(max(r, lo), hi)
        return NaR('overflow')
    return spec


for _n, _f, _lat in (('add', operator.add, 1), ('sub', operator.sub, 1),
                     ('mul', operator.mul, 3)):
    reg(_n, 'op', 'exu', _lat, 2, 2, ibin(lambda a, b, w, f=_f: f(a, b)))
    for _sg in 'su':
        for _md in 'sxw':
            reg(_n + _sg + _md, 'op', 'exu', _lat, 2, 2,
                ibin(arith(_f, _sg == 's', _md), wide=_md == 'w'))


def sdiv(a, b, w):
    a, b = sx(a, w), sx(b, w)
    if b == 0:
        return NaR('divzero')
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def srem(a, b, w):
    q = sdiv(a, b, w)
    return q if isinstance(q, NaR) else sx(a, w) - q * sx(b, w)


def udiv(a, b, w):
    return NaR('divzero') if b == 0 else a // b


def urem(a, b, w):
    return NaR('divzero') if b == 0 else a % b


def shl(a, b, w):
    return a << b if b < 8 * w else 0


def shru(a, b, w):
    return a >> b


def shrs(a, b, w):
    return sx(a, w) >> min(b, 8 * w)


def rotl(a, b, w):
    b %= 8 * w
    return (a << b) | (a >> (8 * w - b))


def rotr(a, b, w):
    return rotl(a, 8 * w - b % (8 * w), w)


def cmp(f, signed):
    if signed:
        return lambda a, b, w: int(f(sx(a, w), sx(b, w)))
    return lambda a, b, w: int(f(a, b))


reg('divs div', 'op', 'exu', 6, 2, 2, ibin(sdiv))
reg('divu', 'op', 'exu', 6, 2, 2, ibin(udiv))
reg('rems rem', 'op', 'exu', 6, 2, 2, ibin(srem))
reg('remu', 'op', 'exu', 6, 2, 2, ibin(urem))
reg('divrems divrem', 'op', 'exu', 6, 2, 2, ibin2(sdiv, srem))
reg('divremu', 'op', 'exu', 6, 2, 2, ibin2(udiv, urem))
reg('and', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a & b))
reg('or', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a | b))
reg('xor', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a ^ b))
reg('shiftl shl', 'op', 'exu', 1, 2, 2, ibin(shl))
reg('shiftru shr', 'op', 'exu', 1, 2, 2, ibin(shru))
reg('shiftrs sar', 'op', 'exu', 1, 2, 2, ibin(shrs))
reg('rotl', 'op', 'exu', 1, 2, 2, ibin(rotl))
reg('rotr', 'op', 'exu', 1, 2, 2, ibin(rotr))
reg('test', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: (a >> b) & 1))
reg('set', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a | (1 << b)))
reg('reset', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a & ~(1 << b)))
reg('flip', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a ^ (1 << b)))
reg('mins', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a if sx(a, w) <= sx(b, w) else b))
reg('maxs', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: a if sx(a, w) >= sx(b, w) else b))
reg('minu', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: min(a, b)))
reg('maxu', 'op', 'exu', 1, 2, 2, ibin(lambda a, b, w: max(a, b)))
reg('eql', 'op', 'exu', 1, 2, 2, ibin(cmp(operator.eq, False)))
reg('neq', 'op', 'exu', 1, 2, 2, ibin(cmp(operator.ne, False)))
for _n, _f in (('lss', operator.lt), ('leq', operator.le),
               ('gtr', operator.gt), ('geq', operator.ge)):
    reg(_n + 's ' + _n, 'op', 'exu', 1, 2, 2, ibin(cmp(_f, True)))
    reg(_n + 'u', 'op', 'exu', 1, 2, 2, ibin(cmp(_f, False)))

reg('neg', 'op', 'exu', 1, 1, 1, iun(lambda a, w: -a))
reg('abs', 'op', 'exu', 1, 1, 1, iun(lambda a, w: abs(sx(a, w))))
reg('not', 'op', 'exu', 1, 1, 1, iun(lambda a, w: ~a))
reg('countlz', 'op', 'exu', 1, 1, 1, iun(lambda a, w: 8 * w - a.bit_length()))
reg('counttz', 'op', 'exu', 1, 1, 1,
    iun(lambda a, w: (a & -a).bit_length() - 1 if a else 8 * w))
reg('popcount', 'op', 'exu', 1, 1, 1, iun(lambda a, w: bin(a).count('1')))


# --- 幅変換 -----------------------------------------------------------------

def widen(signed):
    def fn(m, fr, o):
        x = m.val(fr, o.args[0])
        wo = m.wspec(o.args[1])[0] if len(o.args) > 1 else 2 * x.w
        if wo <= x.w or wo not in WNAME:
            raise MillError(f'cannot widen {WNAME[x.w]} to {wo} bytes')
        r = lanewise(lambda a: sx(a, x.w) if signed else a, (x,), wo)
        if x.vec:
            if wo != 2 * x.w:
                raise MillError('vector widen doubles the width')
            return m.split(r)
        return [r]
    return fn


def narrow(mode):
    """mode: m=切り捨て, s=符号付き飽和, u=符号なし飽和"""
    def conv(a, w, wo):
        if mode == 'm':
            return a
        if mode == 's':
            lo, hi = srange(wo, True)
            return min(max(sx(a, w), lo), hi)
        return min(a, mask(wo))

    def fn(m, fr, o):
        if len(o.args) == 2 and not o.args[1].is_ws():
            a, b = m.unify(m.operands(fr, o.args))
            if not a.vec or a.w == 1:
                raise MillError('narrow(v1, v2) takes two vectors')
            wo = a.w // 2
            lanes = Val(a.w, a.lanes + b.lanes)
            return [Val(wo, lanewise(lambda x: conv(x, a.w, wo), (lanes,), wo).lanes, True)]
        x = m.val(fr, o.args[0])
        wo = m.wspec(o.args[1])[0] if len(o.args) > 1 else x.w // 2
        if x.vec or wo >= x.w or wo not in WNAME:
            raise MillError(f'cannot narrow {x} to {wo} bytes')
        return [lanewise(lambda a: conv(a, x.w, wo), (x,), wo)]
    return fn


reg('widens', 'op', 'exu', 1, 1, 2, widen(True))
reg('widenu widen', 'op', 'exu', 1, 1, 2, widen(False))
reg('narrow', 'op', 'exu', 1, 1, 2, narrow('m'))
reg('narrows', 'op', 'exu', 1, 1, 2, narrow('s'))
reg('narrowu', 'op', 'exu', 1, 1, 2, narrow('u'))


# --- 浮動小数 ---------------------------------------------------------------

def fdiv(a, b):
    if b == 0:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1, b)
    return a / b


def fmin(a, b):
    return b if math.isnan(a) else a if math.isnan(b) else min(a, b)


def fmax(a, b):
    return b if math.isnan(a) else a if math.isnan(b) else max(a, b)


def fop(f, n=2, cmpop=False):
    def fn(m, fr, o):
        xs = m.unify(m.operands(fr, o.args), fl=True)
        w = fwidth(xs[0].w)
        if cmpop:
            return [lanewise(lambda *a: int(f(*(fdec(x, w) for x in a))), xs)]
        return [lanewise(lambda *a: fenc(f(*(fdec(x, w) for x in a)), w), xs)]
    return fn


def fbits(f):
    def fn(m, fr, o):
        a, = m.unify(m.operands(fr, o.args), fl=True)
        w = fwidth(a.w)
        return [lanewise(lambda x: f(x, 1 << (8 * w - 1)), (a,))]
    return fn


reg('addf', 'op', 'exu', 3, 2, 2, fop(operator.add))
reg('subf', 'op', 'exu', 3, 2, 2, fop(operator.sub))
reg('mulf', 'op', 'exu', 3, 2, 2, fop(operator.mul))
reg('divf', 'op', 'exu', 10, 2, 2, fop(fdiv))
reg('fmaf', 'op', 'exu', 4, 3, 3, fop(lambda a, b, c: a * b + c))
reg('sqrtf', 'op', 'exu', 10, 1, 1,
    fop(lambda a: math.sqrt(a) if a >= 0 else math.nan))
reg('minf', 'op', 'exu', 1, 2, 2, fop(fmin))
reg('maxf', 'op', 'exu', 1, 2, 2, fop(fmax))
reg('negf', 'op', 'exu', 1, 1, 1, fbits(lambda x, s: x ^ s))
reg('absf', 'op', 'exu', 1, 1, 1, fbits(lambda x, s: x & ~s))
reg('eqlf', 'op', 'exu', 1, 2, 2, fop(operator.eq, cmpop=True))
reg('neqf', 'op', 'exu', 1, 2, 2, fop(operator.ne, cmpop=True))
reg('lssf', 'op', 'exu', 1, 2, 2, fop(operator.lt, cmpop=True))
reg('leqf', 'op', 'exu', 1, 2, 2, fop(operator.le, cmpop=True))
reg('gtrf', 'op', 'exu', 1, 2, 2, fop(operator.gt, cmpop=True))
reg('geqf', 'op', 'exu', 1, 2, 2, fop(operator.ge, cmpop=True))
reg('isnanf', 'op', 'exu', 1, 1, 1, fop(math.isnan, cmpop=True))


def cvt(src, dst):
    """src/dst: s=符号付き整数, u=符号なし整数, f=浮動小数"""
    def fn(m, fr, o):
        x = m.val(fr, o.args[0])
        wi = x.w
        wo = m.wspec(o.args[1])[0] if len(o.args) > 1 else wi
        if x.vec and wo != wi:
            raise MillError('vector conversion keeps the width')
        if src == 'f':
            fwidth(wi)
        if dst == 'f':
            fwidth(wo)

        def conv(a):
            v = fdec(a, wi) if src == 'f' else sx(a, wi) if src == 's' else a
            if dst == 'f':
                return fenc(float(v), wo)
            if src == 'f':
                if math.isnan(v) or math.isinf(v):
                    return NaR('fpconv')
                v = int(v)
            lo, hi = srange(wo, dst == 's')
            return v if lo <= v <= hi else NaR('fpconv')
        return [lanewise(conv, (x,), wo)]
    return fn


reg('cvtsf', 'op', 'exu', 2, 1, 2, cvt('s', 'f'))
reg('cvtuf', 'op', 'exu', 2, 1, 2, cvt('u', 'f'))
reg('cvtfs', 'op', 'exu', 2, 1, 2, cvt('f', 's'))
reg('cvtfu', 'op', 'exu', 2, 1, 2, cvt('f', 'u'))
reg('cvtff', 'op', 'exu', 2, 2, 2, cvt('f', 'f'))


# --- メタデータ -------------------------------------------------------------

@defop('isnar', 'op', 'exu', 1, 1)
def _isnar(m, fr, o):
    x = m.val(fr, o.args[0])
    return [Val(x.w, [int(isinstance(e, NaR)) for e in x.lanes], x.vec)]


@defop('isnone', 'op', 'exu', 1, 1)
def _isnone(m, fr, o):
    x = m.val(fr, o.args[0])
    return [Val(x.w, [int(e is NONE) for e in x.lanes], x.vec)]


# --- ベクトル ---------------------------------------------------------------

def vector(m, fr, a):
    v = m.operand(fr, a)
    if not isinstance(v, Val) or not v.vec:
        raise MillError(f'{a.text} is not a vector')
    return v


def lane_index(m, fr, a):
    i = m.operand(fr, a)
    if isinstance(i, Val):
        if i.vec:
            raise MillError('vector used as lane index')
        return i.x
    if not isinstance(i, int):
        raise MillError(f'bad lane index: {a.text}')
    return i


@defop('splat', 'op', 'exu', 1, 1, 2)
def _splat(m, fr, o):
    x = m.operand(fr, o.args[0])
    if isinstance(x, Val):
        if x.vec:
            raise MillError('splat of a vector')
        return [Val(x.w, [x.x] * m.nlanes(x.w, True), True)]
    w = m.wspec(o.args[1])[0] if len(o.args) > 1 else 8
    return [m.lit(x, w, True, isinstance(x, float))]


@defop('extract', 'op', 'exu', 1, 2)
def _extract(m, fr, o):
    v, i = vector(m, fr, o.args[0]), lane_index(m, fr, o.args[1])
    if not isinstance(i, int):
        return [Val(v.w, [i])]
    return [Val(v.w, [v.lanes[i] if 0 <= i < len(v.lanes) else NaR('index')])]


@defop('inject', 'op', 'exu', 1, 3)
def _inject(m, fr, o):
    v, i = vector(m, fr, o.args[0]), lane_index(m, fr, o.args[1])
    x = m.operand(fr, o.args[2])
    x = x if isinstance(x, Val) else m.lit(x, v.w, False)
    if x.vec or x.w != v.w:
        raise MillError(f'cannot inject {x} into {v}')
    if not isinstance(i, int) or not 0 <= i < len(v.lanes):
        return [Val(v.w, [i if not isinstance(i, int) else NaR('index')] * len(v.lanes), True)]
    lanes = v.lanes[:]
    lanes[i] = x.x
    return [Val(v.w, lanes, True)]


@defop('shuffle', 'op', 'exu', 1, 2, None)
def _shuffle(m, fr, o):
    v = vector(m, fr, o.args[0])
    idx = [m.imm_int(a) for a in o.args[1:]]
    if len(idx) != len(v.lanes) or not all(0 <= i < len(v.lanes) for i in idx):
        raise MillError(f'shuffle needs {len(v.lanes)} lane indices')
    return [Val(v.w, [v.lanes[i] for i in idx], True)]


@defop('any', 'op', 'exu', 1, 1)
def _any(m, fr, o):
    v = vector(m, fr, o.args[0])
    e = meta(v.lanes)
    return [Val(v.w, [e if e is not None else int(any(v.lanes))])]


@defop('all', 'op', 'exu', 1, 1)
def _all(m, fr, o):
    v = vector(m, fr, o.args[0])
    e = meta(v.lanes)
    return [Val(v.w, [e if e is not None else int(all(v.lanes))])]


@defop('mask', 'op', 'exu', 1, 1)
def _mask(m, fr, o):
    v = vector(m, fr, o.args[0])
    e = meta(v.lanes)
    return [Val(8, [e if e is not None else
                    sum(1 << i for i, x in enumerate(v.lanes) if x)])]


def smear(inclusive):
    def fn(m, fr, o):
        v = vector(m, fr, o.args[0])
        out, seen = [], 0
        for e in v.lanes:
            if not isinstance(e, int):
                out.append(e)
                continue
            if inclusive:
                seen |= e != 0
            out.append(int(seen))
            seen |= e != 0
        return [Val(v.w, out, True)]
    return fn


reg('smeari', 'op', 'exu', 1, 1, 1, smear(True))
reg('smearx', 'op', 'exu', 1, 1, 1, smear(False))


# --- reader フェーズ --------------------------------------------------------

@defop('con', 'reader', 'flow', 1, 1, 2)
def _con(m, fr, o):
    x = m.operand(fr, o.args[0])
    if isinstance(x, Val):
        raise MillError('con takes an immediate')
    if isinstance(x, str):
        x = m.func_address(x)
    w, vec = m.wspec(o.args[1]) if len(o.args) > 1 else (8, False)
    return [m.lit(x, w, vec, isinstance(x, float))]


@defop('rd', 'reader', 'flow', 1, 1)
def _rd(m, fr, o):
    a = o.args[0]
    r = a.name or a.text
    if r == 'fp':
        return [Val(8, [fr.fp])]
    if r == 'cycle':
        return [Val(8, [m.st['cycles']])]
    raise MillError(f'unknown special register: {r}')


@defop('fill', 'reader', 'flow', 1, 1)
def _fill(m, fr, o):
    off = m.imm_int(o.args[0])
    if off not in fr.scratch:
        raise MillError(f'fill from scratchpad offset {off} that was never spilled')
    m.st['fills'] += 1
    return [fr.scratch[off]]


@defop('pickup', 'reader', 'flow', 1, 1)
def _pickup(m, fr, o):
    tag = m.operand(fr, o.args[0])
    if tag not in fr.pickups:
        raise MillError(f'no pending load tagged "{tag}"')
    return fr.pickups.pop(tag)()


@defop('none', 'reader', 'flow', 1, 0, 1)
def _none(m, fr, o):
    w, vec = m.wspec(o.args[0]) if o.args else (8, False)
    return [Val(w, [NONE] * m.nlanes(w, vec), vec)]


@defop('nar', 'reader', 'flow', 1, 0, 1)
def _nar(m, fr, o):
    w, vec = m.wspec(o.args[0]) if o.args else (8, False)
    return [Val(w, [NaR('nar')] * m.nlanes(w, vec), vec)]


# --- メモリ / フレーム ------------------------------------------------------

def mem_args(m, fr, args, with_val):
    """(base, off[, idx, scale][, val]) を解釈する"""
    n = len(args) - with_val
    if n == 2:
        base, off, idx, scale = args[0], args[1], None, 1
    elif n == 4:
        base, off, idx, scale = args[0], args[1], args[2], m.imm_int(args[3])
    else:
        raise MillError('address is (base, offset) or (base, offset, index, scale)')
    addr = m.address(m.operand(fr, base), m.operand(fr, off),
                     m.operand(fr, idx) if idx else 0, scale)
    return addr, (m.operand(fr, args[-1]) if with_val else None)


@defop('load', 'op', 'flow', 1, 3, 6)
def _load(m, fr, o):
    args = o.args
    k = next((k for k in (2, 4) if k < len(args) and args[k].is_ws()), None)
    if k is None or len(args) > k + 2:
        raise MillError('usage: load(base, off[, idx, scale], width[, delay|"tag"])')
    addr, _ = mem_args(m, fr, args[:k], False)
    w, vec = m.wspec(args[k])
    delay, tag = 1, None
    if len(args) > k + 1:
        d = m.operand(fr, args[k + 1])
        if isinstance(d, str):
            tag = d
        elif isinstance(d, int) and d >= 1:
            delay = 1 if m.untimed else d
        else:
            raise MillError(f'bad load delay: {args[k + 1].text}')
    return Deferred(delay, lambda: [m.read(addr, w, vec)], tag)


@defop('store', 'writer', 'flow', 1, 3, 6)
def _store(m, fr, o):
    args, ws = o.args, None
    if len(args) in (4, 6) and args[-1].is_ws():
        ws, args = m.wspec(args[-1]), args[:-1]
    addr, v = mem_args(m, fr, args, True)
    if not isinstance(v, Val):
        w, vec = ws or (8, False)
        v = m.lit(v, w, vec, isinstance(v, float))
    elif ws and ws != (v.w, v.vec):
        if v.vec or ws[1]:
            raise MillError(f'cannot store {v} as {args[-1].text}')
        e = v.x
        v = Val(ws[0], [e & mask(ws[0]) if isinstance(e, int) else e])
    if isinstance(addr, NaR):
        raise Fault(f'store through {addr}')
    if addr is not NONE:
        m.write(addr, v)


@defop('spill', 'writer', 'flow', 1, 2)
def _spill(m, fr, o):
    off = m.imm_int(o.args[0])
    v = m.val(fr, o.args[1])
    size = v.w * len(v.lanes)
    if off < 0 or off + size > fr.scratch_size:
        raise MillError(f'spill outside scratchpad (scratchf({fr.scratch_size}))')
    fr.scratch[off] = v
    m.st['spills'] += 1


@defop('scratchf', 'op', 'flow', 1, 1)
def _scratchf(m, fr, o):
    n = m.imm_int(o.args[0])
    if not 0 <= n <= m.scratch_max:
        raise MillError(f'scratchpad of {m.member} is {m.scratch_max} bytes')
    fr.scratch_size = n
    return []


@defop('stackf', 'op', 'flow', 1, 1)
def _stackf(m, fr, o):
    fr.fp = m.alloc(m.imm_int(o.args[0]))
    return []


@defop('alloca', 'op', 'flow', 1, 1)
def _alloca(m, fr, o):
    n = m.operand(fr, o.args[0])
    if isinstance(n, Val):
        if not isinstance(n.x, int):
            return [Val(8, [n.x])]
        n = n.x
    return [Val(8, [m.alloc(n)])]


# --- call フェーズ ----------------------------------------------------------

def call_op(cond):
    def fn(m, fr, o):
        args = o.args
        if cond is not None:
            if m.cond(m.operand(fr, args[0])) != cond:
                return []
            args = args[1:]
        target = m.operand(fr, args[0])
        vals = [m.val(fr, a) for a in args[1:]]
        return m.invoke(target, vals)
    return fn


reg('call', 'call', 'flow', 1, 1, None, call_op(None), target=0)
reg('calltr', 'call', 'flow', 1, 2, None, call_op(True), target=1)
reg('callfl', 'call', 'flow', 1, 2, None, call_op(False), target=1)


# --- pick フェーズ ----------------------------------------------------------

@defop('pick', 'pick', 'exu', 1, 3)
def _pick(m, fr, o):
    c = m.operand(fr, o.args[0])
    a, b = m.unify(m.operands(fr, o.args[1:]))
    if not isinstance(c, Val):
        return [a if c else b]
    if not c.vec:
        e = c.x
        if not isinstance(e, int):
            return [Val(a.w, [e] * len(a.lanes), a.vec)]
        return [a if e else b]
    if not a.vec or len(c.lanes) != len(a.lanes):
        raise MillError(f'pick selector {c} does not match {a}')
    return [Val(a.w, [e if not isinstance(e, int) else x if e else y
                      for e, x, y in zip(c.lanes, a.lanes, b.lanes)], True)]


# --- writer フェーズ (制御) -------------------------------------------------

def branch_op(kind, cond):
    """kind: br / retn / inner / leave。cond: None=無条件, True/False=条件付き"""
    def fn(m, fr, o):
        args = o.args
        if cond is not None:
            if m.cond(m.operand(fr, args[0])) != cond:
                return None
            args = args[1:]
        if kind == 'retn':
            return ('retn', [m.val(fr, a) for a in args])
        vals = [m.val(fr, a) for a in args[1:]]
        return (kind, args[0].name, vals if vals or kind != 'br' else None)
    return fn


reg('br', 'writer', 'flow', 1, 1, None, branch_op('br', None), label=0)
reg('brtr', 'writer', 'flow', 1, 2, None, branch_op('br', True), label=1)
reg('brfl', 'writer', 'flow', 1, 2, None, branch_op('br', False), label=1)
reg('retn', 'writer', 'flow', 1, 0, None, branch_op('retn', None))
reg('retntr', 'writer', 'flow', 1, 1, None, branch_op('retn', True))
reg('retnfl', 'writer', 'flow', 1, 1, None, branch_op('retn', False))
reg('inner', 'writer', 'flow', 1, 1, None, branch_op('inner', None), label=0)
reg('leave', 'writer', 'flow', 1, 1, None, branch_op('leave', None), label=0)
reg('leavetr', 'writer', 'flow', 1, 2, None, branch_op('leave', True), label=1)
reg('leavefl', 'writer', 'flow', 1, 2, None, branch_op('leave', False), label=1)


@defop('conform', 'writer', 'flow', 1, 0, None)
def _conform(m, fr, o):
    return ('belt', [m.val(fr, a) for a in o.args])


@defop('rescue', 'writer', 'flow', 1, 1, None)
def _rescue(m, fr, o):
    idx = []
    for a in o.args:
        if a.belt is None:
            raise MillError(f'rescue takes belt positions: {a.text}')
        m.operand(fr, a)
        idx.append(a.belt)
    rest = [v for i, v in enumerate(fr.belt) if i not in idx]
    return ('belt', [fr.belt[i] for i in idx] + rest)


@defop('nop', None, 'any', 1, 0, 1)
def _nop(m, fr, o):
    return []


# ---------------------------------------------------------------------------
# 組み込み関数 (OS サービス相当)
# ---------------------------------------------------------------------------

def scalar_arg(name, args, i=0):
    if i >= len(args):
        raise MillError(f'{name}: missing argument')
    x = args[i]
    if x.vec:
        raise MillError(f'{name}: vector argument')
    if isinstance(x.x, NaR):
        raise Fault(f'{name} of {x.x}')
    return x, x.x


def b_putchar(m, args):
    x, e = scalar_arg('putchar', args)
    if e is not NONE:
        m.out.write(bytes([e & 0xff]))
    return []


def b_getchar(m, args):
    m.out.flush()
    c = sys.stdin.buffer.read(1)
    return [Val(4, [c[0] if c else mask(4)])]


def b_puti(m, args):
    x, e = scalar_arg('puti', args)
    m.out.write(str(e if e is NONE else sx(e, x.w)).encode())
    return []


def b_putu(m, args):
    x, e = scalar_arg('putu', args)
    m.out.write(str(e).encode())
    return []


def b_putf(m, args):
    x, e = scalar_arg('putf', args)
    m.out.write((str(e) if e is NONE else fstr(e, fwidth(x.w))).encode())
    return []


def b_puts(m, args):
    x, a = scalar_arg('puts', args)
    if a is NONE:
        return []
    out = bytearray()
    while True:
        if not m.valid(a, 1):
            raise Fault(f'puts: invalid address 0x{a:x}')
        if m.mem[a] == 0:
            break
        out.append(m.mem[a])
        a += 1
    m.out.write(bytes(out))
    return []


def b_exit(m, args):
    x, e = scalar_arg('exit', args)
    raise Halt(0 if e is NONE else sx(e, x.w))


BUILTINS = {
    'putchar': b_putchar, 'getchar': b_getchar, 'puti': b_puti, 'putu': b_putu,
    'putf': b_putf, 'puts': b_puts, 'exit': b_exit,
}


# ---------------------------------------------------------------------------
# マシン
# ---------------------------------------------------------------------------

class Frame:
    """関数1回分の実行状態。呼び出し中は spiller が退避していると考える"""
    def __init__(self, m, name, args):
        self.name = name
        self.body, self.labels = m.funcs[name]
        self.belt = list(args)
        self.pc = 0
        self.t = 0                  # フレーム内の時刻 (callee の実行中は進まない)
        self.seq = 0
        self.inflight = []          # [due, seq, thunk]
        self.pickups = {}
        self.scratch = {}
        self.scratch_size = 0
        self.loops = []             # inner で退避したベルト
        self.sp = self.fp = m.sp

    def drop(self, vals, n):
        for v in vals:
            self.belt.insert(0, v)
        del self.belt[n:]

    def schedule(self, due, thunk):
        self.inflight.append((due, self.seq, thunk))
        self.seq += 1

    def retire(self, n):
        due = sorted(x for x in self.inflight if x[0] <= self.t)
        if due:
            self.inflight = [x for x in self.inflight if x[0] > self.t]
            for _, _, thunk in due:
                self.drop(thunk(), n)


class Mill:
    def __init__(self, member='tin', untimed=False):
        cfg = MEMBERS[member]
        self.member = member
        self.belt_len = cfg['belt']
        self.scratch_max = cfg['scratch']
        self.vec_bytes = cfg['vec']
        self.slots = {'exu': cfg['exu'], 'flow': cfg['flow']}
        self.untimed = untimed
        self.mem = bytearray(MEM_SIZE)
        self.ro = []                # 読み出し専用領域 [(start, end)]
        self.symbols = {}           # データラベル -> アドレス
        self.funcs = {}             # name -> (instrs, labels)
        self.faddr = {}             # 関数名 -> コードアドレス
        self.fname_at = {}          # コードアドレス -> 関数名
        self.trace = False
        self.max_cycles = 0
        self.sp = MEM_SIZE
        self.data_end = DATA_BASE
        self.depth = 0
        self.out = sys.stdout.buffer
        self.st = dict.fromkeys(('cycles', 'instrs', 'ops', 'calls', 'maxdepth',
                                 'loads', 'stores', 'spills', 'fills'), 0)

    # --- アセンブル -------------------------------------------------------

    def load(self, src, filename='<input>'):
        section, dp = '.code', DATA_BASE
        fixups, code = [], []
        for lineno, raw in enumerate(src.splitlines(), 1):
            line = strip_comment(raw).strip()
            if not line:
                continue
            try:
                if line in ('.data', '.rodata', '.code', '.text'):
                    section = '.code' if line == '.text' else line
                elif section == '.code':
                    code.append((lineno, line))
                else:
                    start = dp
                    dp = self.data_line(line, dp, lineno, fixups)
                    if section == '.rodata' and dp > start:
                        self.ro.append((start, dp))
            except (MillError, ValueError) as e:
                raise MillError(f'{filename}:{lineno}: {e}') from None
        self.data_end = dp
        try:
            instrs = split_instrs(code)
        except MillError as e:
            raise MillError(f'{filename}:{e}') from None
        self.code_pass(instrs, filename)
        for i, name in enumerate(list(BUILTINS) + list(self.funcs)):
            self.faddr[name] = FUNC_BASE + 16 * i
            self.fname_at[FUNC_BASE + 16 * i] = name
        for name in self.funcs:
            if name in self.symbols:
                raise MillError(f'{filename}: "{name}" is both a function and a label')
        for addr, w, item, lineno in fixups:
            try:
                v = self.const(item)
                if isinstance(v, float):
                    raise MillError(f'float in integer data: {item}')
                self.mem[addr:addr + w] = (v & mask(w)).to_bytes(w, 'little')
            except (MillError, ValueError) as e:
                raise MillError(f'{filename}:{lineno}: {e}') from None
        self.resolve(filename)

    def data_line(self, line, dp, lineno, fixups):
        m = LABEL_RE.match(line)
        if m:
            label = m.group(1)
            if label in self.symbols:
                raise MillError(f'duplicate label: {label}')
            self.symbols[label] = dp
            line = m.group(2).strip()
            if not line:
                return dp
        kind, arg = (line.split(None, 1) + [''])[:2]
        data = b''
        if kind in ('.string', '.ascii'):
            if not is_quoted(arg):
                raise MillError(f'{kind} needs a quoted string')
            data = unescape(arg[1:-1]) + (b'\0' if kind == '.string' else b'')
        elif kind in ('.byte', '.half', '.word', '.dword', '.quad'):
            w = WIDTH[kind[1]]
            for item in split_top(arg, ','):
                fixups.append((dp + len(data), w, item, lineno))
                data += bytes(w)
        elif kind in ('.float', '.double'):
            w = 4 if kind == '.float' else 8
            for item in split_top(arg, ','):
                data += fenc(float(item), w).to_bytes(w, 'little')
        elif kind in ('.zero', '.space'):
            data = bytes(int(arg, 0))
        elif kind == '.align':
            n = int(arg, 0)
            data = bytes(-dp % n)
        else:
            raise MillError(f'unknown directive: {kind}')
        if dp + len(data) > MEM_SIZE // 2:
            raise MillError('data segment too large')
        self.mem[dp:dp + len(data)] = data
        return dp + len(data)

    def code_pass(self, instrs, filename):
        cur = None
        self.pending = []
        for line, text in instrs:
            try:
                ops = [(parse_op(t), t) for t in split_top(text, ',')]
                name, args = ops[0][0]
                if name in ('F', 'L'):
                    if len(ops) != 1 or len(args) != 1 or not is_quoted(args[0]):
                        raise MillError(f'usage: {name}("name");')
                    label = args[0][1:-1]
                    if name == 'F':
                        if label in self.funcs or label in BUILTINS:
                            raise MillError(f'duplicate function: {label}')
                        cur = label
                        self.funcs[cur] = ([], {})
                        continue
                    if cur is None:
                        raise MillError('label outside a function')
                    body, labels = self.funcs[cur]
                    if label in labels:
                        raise MillError(f'duplicate label: {label}')
                    labels[label] = len(body)
                    continue
                if cur is None:
                    raise MillError('instruction outside a function (missing F("name");)')
                self.funcs[cur][0].append((line, ops))
            except MillError as e:
                raise MillError(f'{filename}:{line}: {e}') from None

    def resolve(self, filename):
        """命令を前処理し、ラベル・呼び先・スロット数を検査する"""
        for fname, (body, labels) in self.funcs.items():
            for i, (line, raw) in enumerate(body):
                try:
                    ops = [self.make_op(name, args, text, labels)
                           for (name, args), text in raw]
                    for side, n in self.slots.items():
                        used = sum(o.spec.side == side for o in ops)
                        if used > n:
                            raise MillError(f'{used} {side} ops in one instruction '
                                            f'({self.member} has {n} {side} slots)')
                    body[i] = Instr(line, ops)
                except MillError as e:
                    raise MillError(f'{filename}:{line}: {e}') from None
        if 'main' not in self.funcs:
            raise MillError(f'{filename}: no main function')

    def make_op(self, name, texts, text, labels):
        spec = OPS.get(name)
        if spec is None:
            raise MillError(f'unknown op: {name}')
        n = len(texts)
        if n < spec.nmin or (spec.nmax is not None and n > spec.nmax):
            raise MillError(f'wrong number of arguments: {text}')
        args = [self.make_arg(t, name == 'rd') for t in texts]
        if spec.label is not None:
            a = args[spec.label]
            if a.name is None or a.name not in labels:
                raise MillError(f'undefined label: {a.text}')
        if spec.target is not None:
            a = args[spec.target]
            if a.name is not None and a.name not in self.faddr:
                raise MillError(f'undefined function: {a.text}')
        if name == 'nop' and args and (not isinstance(args[0].imm, int) or args[0].imm < 1):
            raise MillError('nop(n) needs n >= 1')
        return Op(name, args, spec, text)

    def make_arg(self, text, allow_ident=False):
        a = Arg(text)
        m = BELT_RE.match(text)
        if m:
            a.belt = int(m.group(1))
            if a.belt >= self.belt_len:
                raise MillError(f'{text}: belt of {self.member} has {self.belt_len} positions')
            return a
        if is_quoted(text):
            a.name = text[1:-1]
            return a
        m = WSPEC_RE.match(text)
        if m:
            a.ws = (WIDTH[m.group(1)], m.group(2) == 'v')
        try:
            a.imm = self.const(text)
        except (MillError, ValueError):
            if a.ws is None and not (allow_ident and IDENT_RE.match(text)):
                raise MillError(f'undefined symbol: {text}') from None
        return a

    def const(self, text):
        """即値: 整数・浮動小数・文字・ラベル[+-n]・関数名"""
        text = text.strip()
        m = SYMOFF_RE.match(text)
        if m and (m.group(1) in self.symbols or m.group(1) in self.faddr):
            base, off = self.const(m.group(1)), self.const(m.group(3))
            return base + off if m.group(2) == '+' else base - off
        if text in self.symbols:
            return self.symbols[text]
        if text in self.faddr:
            return self.faddr[text]
        if is_quoted(text, "'"):
            b = unescape(text[1:-1])
            if len(b) != 1:
                raise MillError(f'bad character literal: {text}')
            return b[0]
        try:
            return int(text, 0)
        except ValueError:
            pass
        if re.fullmatch(r'[+-]?\d+', text):
            return int(text, 10)
        if re.fullmatch(r'[+-]?(\d+\.\d*|\.\d+|\d+(\.\d*)?[eE][+-]?\d+|inf|nan)', text):
            return float(text)
        raise MillError(f'undefined symbol: {text}')

    # --- オペランド -------------------------------------------------------

    def operand(self, fr, a):
        if a.belt is not None:
            if a.belt >= len(fr.belt):
                raise MillError(f'{a.text} is empty (belt holds {len(fr.belt)} values)')
            return fr.belt[a.belt]
        if a.imm is not None:
            return a.imm
        if a.name is not None:
            return a.name
        raise MillError(f'{a.text} is not a value')

    def operands(self, fr, args):
        return [self.operand(fr, a) for a in args]

    def val(self, fr, a, w=8):
        x = self.operand(fr, a)
        return x if isinstance(x, Val) else self.lit(x, w, False, isinstance(x, float))

    def imm_int(self, a):
        if a.belt is not None or not isinstance(a.imm, int):
            raise MillError(f'integer immediate expected: {a.text}')
        return a.imm

    def wspec(self, a):
        if not a.is_ws():
            raise MillError(f'width (b/h/w/d/q, +v for vector) expected: {a.text}')
        return a.ws

    def nlanes(self, w, vec):
        if not vec:
            return 1
        if w > self.vec_bytes:
            raise MillError(f'{WNAME[w]} lanes do not fit the {self.vec_bytes}-byte vectors of {self.member}')
        return self.vec_bytes // w

    def lit(self, x, w, vec, fl=False):
        if isinstance(x, str):
            raise MillError(f'"{x}" is not a value')
        if fl:
            e = fenc(float(x), fwidth(w))
        elif isinstance(x, float):
            raise MillError(f'float literal {x} in an integer op')
        else:
            e = x & mask(w)
        return Val(w, [e] * self.nlanes(w, vec), vec)

    def unify(self, xs, fl=False):
        """即値を他のオペランドの幅に合わせ、幅とスカラ/ベクトルの一致を検査する"""
        tmpl = next((x for x in xs if isinstance(x, Val)), None)
        w, vec = (tmpl.w, tmpl.vec) if tmpl else (8, False)
        out = []
        for x in xs:
            if isinstance(x, Val):
                if (x.w, x.vec) != (w, vec):
                    raise MillError(f'operand mismatch: {tmpl} and {x}')
                out.append(x)
            else:
                out.append(self.lit(x, w, vec, fl))
        return out

    def split(self, r):
        """拡張演算で幅が倍になったベクトルを2本に分ける"""
        if not r.vec:
            return [r]
        h = len(r.lanes) // 2
        if h == 0:
            raise MillError(f'{WNAME[r.w]} lanes do not fit the vectors of {self.member}')
        return [Val(r.w, r.lanes[:h], True), Val(r.w, r.lanes[h:], True)]

    def cond(self, x):
        if isinstance(x, Val):
            if x.vec:
                raise MillError('vector used as a condition')
            e = x.x
            if isinstance(e, NaR):
                raise Fault(f'branch on {e}')
            if e is NONE:
                raise Fault('branch on None')
            return e != 0
        if isinstance(x, (int, float)):
            return x != 0
        raise MillError(f'bad condition: {x}')

    # --- メモリ -----------------------------------------------------------

    def valid(self, addr, n):
        return NULL_PAGE <= addr and addr + n <= MEM_SIZE

    def address(self, base, off, idx, scale):
        total = 0
        for x, signed, k in ((base, False, 1), (off, True, 1), (idx, True, scale)):
            if isinstance(x, Val):
                if x.vec:
                    raise MillError('vector used as an address')
                e = x.x
                if not isinstance(e, int):
                    return e
                x = sx(e, x.w) if signed else e
            elif not isinstance(x, int):
                raise MillError(f'bad address operand: {x}')
            total += x * k
        return total & mask(8)

    def read(self, addr, w, vec):
        n = self.nlanes(w, vec)
        if not isinstance(addr, int):
            return Val(w, [addr] * n, vec)
        self.st['loads'] += 1
        if not self.valid(addr, w * n):
            return Val(w, [NaR('protect')] * n, vec)
        return Val(w, [int.from_bytes(self.mem[addr + i * w:addr + (i + 1) * w], 'little')
                       for i in range(n)], vec)

    def write(self, addr, v):
        self.st['stores'] += 1
        for i, e in enumerate(v.lanes):
            if e is NONE:
                continue
            if isinstance(e, NaR):
                raise Fault(f'store of {e}')
            a = addr + i * v.w
            if not self.valid(a, v.w):
                raise Fault(f'store to invalid address 0x{a:x}')
            if any(s < a + v.w and a < t for s, t in self.ro):
                raise Fault(f'store to read-only address 0x{a:x}')
            self.mem[a:a + v.w] = e.to_bytes(v.w, 'little')

    def alloc(self, n):
        """スタックから n バイト確保する。新しいフレームは必ず 0 で読める"""
        if not isinstance(n, int) or n < 0:
            raise MillError(f'bad allocation size: {n}')
        sp = (self.sp - n) & ~7
        if sp < self.data_end:
            raise Fault('stack overflow')
        self.mem[sp:self.sp] = bytes(self.sp - sp)
        self.sp = sp
        return sp

    def func_address(self, name):
        if name not in self.faddr:
            raise MillError(f'undefined function: {name}')
        return self.faddr[name]

    # --- 実行 -------------------------------------------------------------

    def invoke(self, target, args):
        if isinstance(target, Val):
            if target.vec:
                raise MillError('vector used as a call target')
            target = target.x
            if isinstance(target, NaR):
                raise Fault(f'call through {target}')
            if target is NONE:
                raise Fault('call through None')
        if isinstance(target, int):
            if target not in self.fname_at:
                raise Fault(f'call to invalid code address 0x{target:x}')
            target = self.fname_at[target]
        return self.call(target, args)

    def call(self, name, args):
        self.st['calls'] += 1
        if name in BUILTINS:
            return BUILTINS[name](self, args)
        if name not in self.funcs:
            raise MillError(f'undefined function: {name}')
        if len(args) > self.belt_len:
            raise MillError(f'{len(args)} arguments do not fit the belt')
        self.depth += 1
        self.st['maxdepth'] = max(self.st['maxdepth'], self.depth)
        if self.depth > MAX_DEPTH:
            raise Fault('call stack overflow (spiller exhausted)')
        fr = Frame(self, name, args)
        try:
            while True:
                if fr.pc >= len(fr.body):
                    raise MillError(f'fell off the end of {name}')
                r = self.step(fr)
                if r is not None:
                    return r
        except MillError as e:
            if e.where is None:
                ins = fr.body[fr.pc] if fr.pc < len(fr.body) else None
                e.where = f'{name}, line {ins.line}' if ins else name
            raise
        finally:
            self.sp = fr.sp
            self.depth -= 1

    def step(self, fr):
        ins = fr.body[fr.pc]
        n = self.belt_len
        self.st['cycles'] += 1
        self.st['instrs'] += 1
        if self.max_cycles and self.st['cycles'] > self.max_cycles:
            raise Fault(f'cycle limit ({self.max_cycles}) exceeded')
        self.st['ops'] += len(ins.ops)
        reader, opph, callph, pick, writer = ins.phase

        drops = []
        for o in reader:
            drops += o.spec.fn(self, fr, o)
        fr.drop(drops, n)

        for o in opph:
            r = o.spec.fn(self, fr, o)
            if isinstance(r, Deferred):
                if r.tag is not None:
                    fr.pickups[r.tag] = r.thunk
                else:
                    fr.schedule(fr.t + r.delay - 1, r.thunk)
            else:
                lat = 1 if self.untimed else o.spec.lat
                fr.schedule(fr.t + lat - 1, lambda r=r: r)
        fr.retire(n)

        for o in callph:
            fr.drop(o.spec.fn(self, fr, o), n)

        drops = []
        for o in pick:
            drops += o.spec.fn(self, fr, o)
        fr.drop(drops, n)

        ctrl, belt = None, None
        for o in writer:
            r = o.spec.fn(self, fr, o)
            if r is None:
                continue
            if r[0] == 'belt':
                belt = r[1]
            elif ctrl is None:
                ctrl = r            # 最初に成立した分岐が勝つ
        if belt is not None:
            fr.belt = belt[:n]

        for _ in range(ins.extra):
            fr.t += 1
            self.st['cycles'] += 1
            fr.retire(n)
        fr.t += 1

        if self.trace:
            fly = f'  (+{len(fr.inflight)} in flight)' if fr.inflight else ''
            print(f'  [{fr.name}:{ins.line}] belt: {fr.belt}{fly}', file=sys.stderr)

        if ctrl is None:
            fr.pc += 1
            return None
        kind = ctrl[0]
        if kind == 'retn':
            return ctrl[1]
        _, label, vals = ctrl
        if kind == 'inner':
            fr.loops.append(fr.belt)
            fr.belt = vals[:n]
        elif kind == 'leave':
            if not fr.loops:
                raise MillError('leave outside of an inner loop')
            fr.belt = fr.loops.pop()
            fr.drop(vals, n)
        elif vals is not None:
            fr.belt = vals[:n]
        fr.pc = fr.labels[label]
        return None

    def run(self, entry='main'):
        return self.call(entry, [])

    def report(self):
        s = self.st
        print(f'member: {self.member} (belt {self.belt_len}, vector {self.vec_bytes} bytes, '
              f'scratchpad {self.scratch_max} bytes)', file=sys.stderr)
        print(f'cycles: {s["cycles"]}  instructions: {s["instrs"]}  ops: {s["ops"]}  '
              f'ops/instr: {s["ops"] / max(s["instrs"], 1):.2f}', file=sys.stderr)
        print(f'calls: {s["calls"]}  max depth: {s["maxdepth"]}  loads: {s["loads"]}  '
              f'stores: {s["stores"]}  spills: {s["spills"]}  fills: {s["fills"]}',
              file=sys.stderr)


def main():
    p = argparse.ArgumentParser(prog='mill.py', description='Mill belt machine simulator')
    p.add_argument('-t', action='store_true', help='trace the belt after each instruction')
    p.add_argument('-s', action='store_true', help='print statistics')
    p.add_argument('-u', action='store_true', help='untimed: ignore op latencies')
    p.add_argument('-m', default='tin', choices=MEMBERS, help='member (default: tin)')
    p.add_argument('-c', type=int, default=0, metavar='N', help='stop after N cycles')
    p.add_argument('file')
    opt = p.parse_args()

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20 * MAX_DEPTH))
    m = Mill(opt.m, opt.u)
    m.trace = opt.t
    m.max_cycles = opt.c
    try:
        with open(opt.file, encoding='utf-8') as f:
            m.load(f.read(), opt.file)
    except (OSError, MillError) as e:
        print(f'mill: {e}', file=sys.stderr)
        sys.exit(2)

    code = 0
    try:
        result = m.run()
        if result:
            e = result[0].x
            if isinstance(e, NaR):
                raise Fault(f'main returned {e}')
            code = 0 if e is NONE else sx(e, result[0].w)
    except Halt as h:
        code = h.code
    except MillError as e:
        m.out.flush()
        kind = 'fault' if isinstance(e, Fault) else 'error'
        print(f'mill: {kind}: {e}' + (f' (in {e.where})' if e.where else ''), file=sys.stderr)
        code = 3 if isinstance(e, Fault) else 2
    m.out.flush()
    if opt.s:
        m.report()
    sys.exit(code & 0xff)


if __name__ == '__main__':
    main()

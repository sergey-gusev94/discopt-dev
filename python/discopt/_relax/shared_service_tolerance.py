"""Outward certificates for the tolerance-relaxed block of every source route.

Pay the verifier and the search tree's row checks, the term-sum checks on
the literal rows, and the matrix check on the affine premises. All allowances
are for the source model. The solve entry refuses rewrites while cuts are live.

Interval endpoints and evaluation errors are outward binary64 enclosures.
Source identities, projections and final sides use exact rationals. Only
+, -, *, reciprocal and square are admitted. No sampled residual is a proof.
"""
from fractions import Fraction as Q
from dataclasses import dataclass
import math
import sys
from discopt.modeling.core import Variable, Constant, UnaryOp, BinaryOp, SumOverExpression
from discopt.solvers._float_environment import standard_float_environment
from discopt.validation.feasibility import ABS_TOL, INT_TOL, BOUND_REL_TOL
from discopt.solver import (
    _NLPBB_EXIT_ABS_TOL, _NLPBB_EXIT_RTOL,
    _SOURCE_BOX_TOL, _SOURCE_ROW_TOL, _TREE_INTEGRALITY_TOL,
)

U = Q(2)**-52
# Absolute error of one operation near zero. The smallest normal number, not
# the smallest subnormal, also covers evaluators that flush subnormals to zero.
TINY = Q(2)**-1022
# Off-link coefficients stay within [1/SPAN, SPAN], so a later product scales
# an earlier absolute error by at most SPAN**2.
SPAN = Q(2)**100
CHECK_EPS = Q(ABS_TOL)*(1+U)**3
# The tree compares the computed violation with this binary64 value exactly.
TREE_EPS = Q(_SOURCE_ROW_TOL)
TERM_ABS = Q(_NLPBB_EXIT_ABS_TOL)
TERM_REL = Q(_NLPBB_EXIT_RTOL)
# Encloses the binary64 scale product, the sum of up to 256 nonzero
# terms, and the threshold's product, addition and residual subtraction.
TERM_PAD = 1 + Q(2)**-38
ROUTES_COVERED = _SOURCE_BOX_TOL <= ABS_TOL and _TREE_INTEGRALITY_TOL <= INT_TOL

class Refuse(Exception):
    pass


def outward(value, upper):
    """Convert an exact input to binary64 in the requested direction."""
    try:result=float(value)
    except (OverflowError,ValueError):raise Refuse()
    if not math.isfinite(result):raise Refuse()
    if not isinstance(value,float):
        exact=Q(result)
        if (upper and exact<value) or (not upper and exact>value):
            result=math.nextafter(result,math.inf if upper else -math.inf)
    if not math.isfinite(result):raise Refuse()
    return result


def directed(value, upper):
    if not math.isfinite(value):raise Refuse()
    result=math.nextafter(value,math.inf if upper else -math.inf)
    if not math.isfinite(result):raise Refuse()
    return result


def add_up(*values):
    result=0.0
    for value in values:result=directed(result+value,True)
    return result


def mul_up(a,b):return directed(a*b,True)


@dataclass
class Interval:
    lo: float
    hi: float
    def __post_init__(a):
        a.lo=outward(a.lo,False);a.hi=outward(a.hi,True)
        if a.lo>a.hi:raise Refuse()
    def __add__(a,b):
        return Interval(directed(a.lo+b.lo,False),directed(a.hi+b.hi,True))
    def __neg__(a):return Interval(-a.hi,-a.lo)
    def __sub__(a,b):return a+-b
    def __mul__(a,b):
        products=[a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi]
        if not all(map(math.isfinite,products)):raise Refuse()
        return Interval(directed(min(products),False),directed(max(products),True))
    def mag(a):return max(abs(a.lo),abs(a.hi))
    def inv(a):
        if a.lo<=0<=a.hi:raise Refuse()
        return Interval(directed(1.0/a.hi,False),directed(1.0/a.lo,True))
    def rounded(a):
        error=add_up(mul_up(float(U),a.mag()),float(TINY))
        return Interval(directed(a.lo-error,False),directed(a.hi+error,True))

ZERO=Interval(0.0,0.0)
ONE=Interval(1.0,1.0)

@dataclass
class Jet:
    value: Interval
    error: float
    grad: dict
    def __post_init__(a):
        a.error=outward(a.error,True)
        if a.error<0:raise Refuse()
        add_up(a.value.mag(),a.error)  # refuse any box permitting overflow
    def __add__(a,b):
        e=add_up(a.error,b.error,mul_up(float(U),add_up(a.value.mag(),b.value.mag(),a.error,b.error)),float(TINY))
        g={j:(a.grad.get(j,ZERO)+b.grad.get(j,ZERO)).rounded() for j in a.grad.keys()|b.grad.keys()}
        return Jet(a.value+b.value,e,g)
    def __neg__(a):return Jet(-a.value,a.error,{j:-v for j,v in a.grad.items()})
    def __sub__(a,b):return a+-b
    def floating(a):
        return Interval(directed(a.value.lo-a.error,False),directed(a.value.hi+a.error,True))
    def __mul__(a,b):
        ma,mb=a.value.mag(),b.value.mag()
        e=add_up(mul_up(ma,b.error),mul_up(mb,a.error),mul_up(a.error,b.error),
                 mul_up(float(U),mul_up(add_up(ma,a.error),add_up(mb,b.error))),float(TINY))
        g={j:((a.grad.get(j,ZERO)*b.floating()).rounded()+(b.grad.get(j,ZERO)*a.floating()).rounded()).rounded() for j in a.grad.keys()|b.grad.keys()}
        return Jet(a.value*b.value,e,g)
    def inv(a):
        v=a.value.inv();f=a.floating().inv().rounded()
        low=min(abs(a.value.lo),abs(a.value.hi))
        gap=directed(low-a.error,False)
        denominator=directed(low*gap,False)
        if low<=a.error or gap<=0 or denominator<=0:raise Refuse()
        e=add_up(directed(a.error/denominator,True),mul_up(float(U),f.mag()),float(TINY))
        factor=-(f*f).rounded()
        return Jet(v,e,{j:(g*factor).rounded() for j,g in a.grad.items()})


def _additive(expr):
    return (type(expr) is SumOverExpression or (type(expr) is UnaryOp and expr.op=='neg')
            or (type(expr) is BinaryOp and expr.op in ('+','-')))


def _leaves(expr,sign,out,count):
    """Signed operands of the maximal additive subtree rooted at expr."""
    count[0]+=1
    if count[0]>256:raise Refuse()
    if type(expr) is SumOverExpression:
        for child in expr.terms:_leaves(child,sign,out,count)
    elif type(expr) is UnaryOp and expr.op=='neg':_leaves(expr.operand,-sign,out,count)
    elif type(expr) is BinaryOp and expr.op in ('+','-'):
        _leaves(expr.left,sign,out,count)
        _leaves(expr.right,sign if expr.op=='+' else -sign,out,count)
    else:out.append((sign,expr))


def _literal(expr):
    """The value of a stored constant or a negated one, else None."""
    if type(expr) is UnaryOp and expr.op=='neg':
        v=_literal(expr.operand)
        return None if v is None else -v
    if type(expr) is Constant and expr.value.shape==():return Q(float(expr.value))
    return None


def _has_variable(expr,count):
    count[0]+=1
    if count[0]>256:raise Refuse()
    if type(expr) is Variable:return True
    if type(expr) is Constant:return False
    if type(expr) is UnaryOp:return _has_variable(expr.operand,count)
    if type(expr) is SumOverExpression:return any(_has_variable(e,count) for e in expr.terms)
    if type(expr) is BinaryOp:return _has_variable(expr.left,count) or _has_variable(expr.right,count)
    raise Refuse()


def _multiplier_paths(expr,small,big,count):
    """Refuse if the constant multipliers on a path can fold out of range.

    The tape may fold the constant multipliers on a path into one rounded
    coefficient, across products, quotients, negations and sums, in any
    order. small and big are the exact products of the multipliers below
    and above 1 in magnitude; every subproduct lies between them.
    """
    count[0]+=1
    if count[0]>4096:raise Refuse()
    if small<Q(2)**-500 or big>Q(2)**500:raise Refuse()
    if type(expr) in (Variable,Constant):return
    if type(expr) is UnaryOp:return _multiplier_paths(expr.operand,small,big,count)
    if type(expr) is SumOverExpression:
        for e in expr.terms:_multiplier_paths(e,small,big,count)
        return
    if type(expr) is not BinaryOp:raise Refuse()
    def scaled(c):
        c=abs(c)
        if not c:return small,big
        return (small*c,big) if c<1 else (small,big*c)
    if expr.op=='*':
        a,b=_literal(expr.left),_literal(expr.right)
        if a is not None:return _multiplier_paths(expr.right,*scaled(a),count)
        if b is not None:return _multiplier_paths(expr.left,*scaled(b),count)
    if expr.op=='/':
        b=_literal(expr.right)
        if b is not None:
            if not b:raise Refuse()
            return _multiplier_paths(expr.left,*scaled(1/b),count)
    _multiplier_paths(expr.left,small,big,count)
    _multiplier_paths(expr.right,small,big,count)


def expression(expr, columns, box, count=None):
    if count is None: count=[0]
    count[0]+=1
    if count[0]>256: raise Refuse()
    # An evaluator that flushes subnormal operands to zero changes a leaf by
    # less than TINY; later operations propagate that input error.
    if type(expr) is Variable and id(expr) in columns:
        j=columns[id(expr)]
        return Jet(box[j],TINY,{j:ONE})
    if type(expr) in (UnaryOp,BinaryOp,SumOverExpression) and _literal(expr) is None:
        # A variable-free compound subtree may be folded by the tape in any
        # order; only literals are admitted.
        if not _has_variable(expr,[0]):raise Refuse()
    if type(expr) is Constant and expr.value.shape==():
        v=Q(float(expr.value))
        # As for off links: no constant chain can reach the subnormal range.
        if v and not 1/SPAN<=abs(v)<=SPAN:raise Refuse()
        return Jet(Interval(v,v),Q(0),{})
    if _additive(expr):
        # The tape lowers a whole additive subtree to one n-ary sum, whose
        # order it may choose. Any order of m terms errs by at most
        # gamma_(m-1) times the sum of their magnitudes and errors.
        leaves=[]
        _leaves(expr,1,leaves,count)
        jets=[expression(e,columns,box,count) if sign>0 else -expression(e,columns,box,count) for sign,e in leaves]
        value=ZERO;grads={};gmag={};magnitude=0.0;error=0.0
        for jet in jets:
            value=value+jet.value
            for j,g in jet.grad.items():
                grads[j]=(grads.get(j,ZERO)+g).rounded()
                gmag[j]=add_up(gmag.get(j,0.0),g.mag())
            magnitude=add_up(magnitude,jet.value.mag(),jet.error)
            error=add_up(error,jet.error)
        m=len(jets)
        gamma=outward((m-1)*U/(1-(m-1)*U),True) if m>1 else 0.0
        # The derivative sums in the same chosen order; widen them alike.
        for j,g in grads.items():
            w=add_up(mul_up(gamma,gmag[j]),m*float(TINY))
            grads[j]=Interval(directed(g.lo-w,False),directed(g.hi+w,True))
        return Jet(value,Q(add_up(error,mul_up(gamma,magnitude),m*float(TINY))),grads)
    if type(expr) is not BinaryOp: raise Refuse()
    a=expression(expr.left,columns,box,count)
    if expr.op=='**':
        if type(expr.right) is not Constant: raise Refuse()
        exponent=float(expr.right.value)
        if exponent==2:return a*a
        if exponent==-1:return a.inv()
        raise Refuse()
    b=expression(expr.right,columns,box,count)
    if expr.op=='*':return a*b
    if expr.op=='/':return a*b.inv()
    raise Refuse()


def tolerance(jet, box):
    terms = [mul_up(v.mag(), box[j].mag()) for j, v in jet.grad.items()]
    scale = max([1.0, *terms])
    threshold = max(mul_up(outward(CHECK_EPS, True), scale), outward(TREE_EPS, True))
    literal = Q(add_up(threshold, jet.error, 3*float(TINY)))
    # Terms include rounded derivatives. The tree and verifier band usually
    # also covers the exit test, which subtracts its relative allowance.
    exit_band = TERM_PAD * (TERM_ABS + TERM_REL * Q(add_up(*terms))) + Q(jet.error) + 3*TINY
    return max(literal, exit_band)


def bound_margin(bound):
    """Enclose declared-bound misses on the verifier, tree and matrix checks."""
    b = abs(Q(bound))
    verifier = Q(ABS_TOL) + Q(BOUND_REL_TOL)*b
    # Matrix checks scale by the candidate |x| <= |bound| + miss.
    # The representability floor has a smaller relative coefficient.
    matrix = TERM_PAD * (TERM_ABS + TERM_REL*b) / (1 - TERM_PAD*TERM_REL)
    margin = max(verifier, matrix)
    return margin + 8*U*(b + margin) + 8*TINY


def polynomial(p,box):
    v=ZERO
    for mon,a in p.items():
        term=Interval(a,a)
        for j in mon:term=term*box[j]
        v=v+term
    return v


def projection_error(p,box,deltas):
    error=Q(0)
    for j,delta in deltas.items():
        derivative={}
        for mon,a in p.items():
            for i,k in enumerate(mon):
                if k==j:
                    key=mon[:i]+mon[i+1:];derivative[key]=derivative.get(key,Q(0))+a
        error+=Q(polynomial(derivative,box).mag())*delta
    return error


def affine_magnitude(expr, columns, count):
    """Uncancelled absolute coefficient and constant contributions."""
    count[0] += 1
    if count[0] > 256:
        raise Refuse()
    if type(expr) is Variable:
        return {columns[id(expr)]: Q(1)}
    if type(expr) is Constant:
        c = abs(Q(float(expr.value)))
        if c and not 1/SPAN <= c <= SPAN:
            raise Refuse()
        return {None: c}
    if type(expr) is UnaryOp and expr.op == 'neg':
        return affine_magnitude(expr.operand, columns, count)
    if type(expr) is SumOverExpression or (type(expr) is BinaryOp and expr.op in ('+', '-')):
        children = expr.terms if type(expr) is SumOverExpression else (expr.left, expr.right)
        total = {}
        for child in children:
            for j, amount in affine_magnitude(child, columns, count).items():
                total[j] = total.get(j, 0) + amount
        return total
    if type(expr) is BinaryOp and expr.op == '*':
        a = affine_magnitude(expr.left, columns, count)
        b = affine_magnitude(expr.right, columns, count)
        if a.keys() != {None}:
            a, b = b, a
        if a.keys() != {None}:
            raise Refuse()
        product = {j: a[None]*v for j, v in b.items()}
        if any(v and not 1/SPAN <= v <= SPAN for v in product.values()):
            raise Refuse()
        return product
    raise Refuse()


def matrix_allowance(magnitude, visits):
    """Return a constant and coordinate weights for affine matrix residuals.

    Bound coefficient assembly and the matrix dot product by their sum of
    absolute contributions. Pay their tolerance separately, including the
    recheck floor (its relative coefficient is below TERM_REL).
    """
    n = 4*visits + 8
    gamma = n*U/(1 - n*U)
    underflow = 2*n*TINY*Q(2)**500
    relative = TERM_PAD*TERM_REL*(1 + gamma)
    weights = {
        j: (gamma + relative)*v + underflow
        for j, v in magnitude.items() if j is not None
    }
    absolute = TERM_PAD*TERM_ABS + gamma*magnitude.get(None, 0) + underflow
    return absolute, weights


def qualify(model,group,capacities,links,packing,work=None):
    """Return (off-load error, active support error) for each mode, or refuse."""
    if work is None:work=[0]
    if not ROUTES_COVERED or not standard_float_environment():raise Refuse()
    # The error model is for the tape evaluator, which keeps gradual underflow
    # and differentiates in the order enclosed here. The JAX evaluator flushes
    # subnormals and associates derivative products differently.
    from discopt._tape_nlp_evaluator import tape_backend_requested, try_build
    if not tape_backend_requested() or try_build(model) is None:raise Refuse()
    def evaluate(expr,columns,box):
        _multiplier_paths(expr,Q(1),Q(1),[0])
        count=[0];jet=expression(expr,columns,box,count)
        work[0]+=count[0]
        if work[0]>20000:raise Refuse()
        return jet
    vs=model._variables;columns={id(v):j for j,v in enumerate(vs)}
    box={}
    for j,v in enumerate(vs):
        lo=float(v.lb);hi=float(v.ub)
        if math.isfinite(lo) and math.isfinite(hi):
            box[j]=Interval(Q(lo)-bound_margin(lo),Q(hi)+bound_margin(hi))
    dy=Q(INT_TOL);s=group[0].service
    lb=Q(float(vs[s].lb))
    slo=lb-bound_margin(lb)
    ds=max(Q(0),-slo)
    matrix_links = {}
    for m in group:
        link,con,_=links[(m.load,m.indicator)]
        _multiplier_paths(con.body,Q(1),Q(1),[0])
        count=[0];mag=affine_magnitude(con.body,columns,count)
        if mag.keys() - {m.load,m.indicator,None}:raise Refuse()
        at,ay,constant=(mag.get(j,Q(0)) for j in (m.load,m.indicator,None))
        n=2*count[0]+4;gamma=n*U/(1-n*U)
        rho=CHECK_EPS*(1+gamma)+gamma
        a=link[(m.load,)];b=abs(link[(m.indicator,)])
        if a<=rho*at:raise Refuse()
        # max(CHECK_EPS, TREE_EPS) pays the absolute part of both routes; rho
        # pays the verifier's scaled part and the evaluation error.
        hi=(b*(1+dy)+abs(link.get((),0))+max(CHECK_EPS,TREE_EPS)+(2*n+8)*TINY*SPAN**2+rho*(ay*(1+dy)+constant))/(a-rho*at)
        absolute, weights = matrix_links[m] = matrix_allowance(mag, count[0])
        lb=Q(float(vs[m.load].lb))
        lo=lb-bound_margin(lb)
        # Solve the matrix inequality for positive loads as well. Negative
        # loads need only the declared lower bound.
        slope = a - weights[m.load]
        if slope <= 0:raise Refuse()
        matrix_hi = (absolute + (b + weights[m.indicator])*(1+dy) + abs(link.get((),0)))/slope
        hi = max(hi, matrix_hi)
        if m.load in box:hi=min(hi,Q(box[m.load].hi))
        box[m.load]=Interval(lo,hi)
        box[m.indicator]=Interval(-dy,1+dy)
    # Packing must exclude two rounded selectors even at its most permissive
    # source tolerance and after all bound/integrality errors.
    p,con,sign=packing
    if any(k[0] not in box for k in p if k):raise Refuse()
    jet=evaluate(con.body,columns,box)
    count=[0];mag=affine_magnitude(con.body,columns,count)
    absolute, weights = matrix_allowance(mag, count[0])
    matrix = absolute + sum((weight*Q(box[j].mag()) for j, weight in weights.items()), Q(0))
    allowance=max(tolerance(jet,box), matrix)
    a=p.get((group[0].indicator,),Q(0))
    lower=p.get((),Q(0))+2*a
    ys={m.indicator for m in group}
    for mon,v in p.items():
        if mon:lower+=v*(-dy if mon[0] in ys else Q(box[mon[0]].lo))
    if lower<=allowance:raise Refuse()
    radius=sum(Q(16384)*m.c/m.alpha*Q(box[m.load].hi)+Q(16129)*m.c*dy for m in group)+ds
    result={}
    for m in group:
        p,den,con,sign,q=capacities[m]
        if any(j not in (s,m.load,m.indicator) for mon in p for j in mon):raise Refuse()
        off,offcon,offsign=links[(m.load,m.indicator)]
        obox=dict(box);obox[s]=Interval(-ds,max(Q(0),radius));obox[m.indicator]=Interval(-dy,dy)
        oj=evaluate(offcon.body,columns,obox)
        absolute, weights = matrix_links[m]
        matrix = absolute + sum((weight*Q(obox[j].mag()) for j, weight in weights.items()), Q(0))
        oe=max(tolerance(oj,obox), matrix)
        loaderror=max(Q(0),(oe-off.get((),0)+abs(off[(m.indicator,)])*dy)/off[(m.load,)])
        active=Q(0);left=Q(0);right=min(m.c,max(Q(0),radius))
        for _ in range(128):
            b=dict(box);b[s]=Interval(min(-ds,left),right) if left==0 else Interval(left,right)
            b[m.indicator]=Interval(1-dy,1+dy)
            b[m.load]=Interval(min(Q(0),b[m.load].lo),b[m.load].hi)
            j=evaluate(con.body,columns,b)
            d=polynomial(den,b)
            if d.lo<=0:raise Refuse()
            e=Q(d.hi)*tolerance(j,b)+projection_error(p,b,{s:ds,m.load:max(Q(0),-Q(box[m.load].lo)),m.indicator:dy})
            active=max(active,e/(q*(m.c+left)))
            if right>=radius:break
            left=right;right=min(2*right,radius)
        else:raise Refuse()
        result[m]=(loaderror,active,max(Q(0),-Q(box[m.load].lo)),Q(box[m.load].hi))
    return result,ds,dy

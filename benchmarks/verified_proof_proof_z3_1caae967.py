import z3
from z3 import BitVec, BitVecVal, Solver, unsat, ULE, ULT, UGE, UGT

# Ring buffer: capacity N = 2^k, 1 <= k <= 31 (representable in 32 bits),
# head/tail are unsigned wrapping 32-bit indices.
# count = tail - head computed modulo 2^32, interpreted unsigned.
# slot(x) = x & (N - 1), which for N = 2^k is x mod N.
# We prove, for every such k, the negations of the safety properties
# are unsatisfiable. Enumerating k = 1..31 is exhaustive for 32-bit N.

def prove_property1(k):
    # 1. 0 <= (tail-head) <= N implies index (tail & (N-1)) never
    #    overwrites an unread slot when (tail-head) < N.
    # Negation: count <= N, count < N, and there exists an unread
    # offset d with 0 <= d < count such that slot(head+d) == slot(tail).
    n_val = 1 << k
    N = BitVecVal(n_val, 32)
    mask = BitVecVal(n_val - 1, 32)
    head = BitVec("head", 32)
    tail = BitVec("tail", 32)
    d = BitVec("d", 32)
    count = tail - head  # wrapping 32-bit subtraction

    s = Solver()
    s.add(ULE(count, N))          # 0 <= count <= N (unsigned)
    s.add(ULT(count, N))          # count < N
    s.add(ULT(d, count))          # d is an unread offset: 0 <= d < count
    # Overwrite of an unread slot:
    s.add(((head + d) & mask) == (tail & mask))
    result = s.check()
    assert result == unsat, f"Property 1 failed for k={k}: {result} {s.model()}"

def prove_property2(k):
    # 2. After pushing 1 element when count < N, new count = count+1 <= N.
    # Negation: count < N (and count <= N) but new_count != count+1 or new_count > N.
    n_val = 1 << k
    N = BitVecVal(n_val, 32)
    head = BitVec("head", 32)
    tail = BitVec("tail", 32)
    count = tail - head
    new_tail = tail + BitVecVal(1, 32)   # wrapping push
    new_count = new_tail - head

    s = Solver()
    s.add(ULE(count, N))
    s.add(ULT(count, N))          # count < N, push enabled
    # Negated safety: new_count != count+1 OR new_count > N
    s.add(z3.Or(new_count != count + BitVecVal(1, 32),
                UGT(new_count, N)))
    result = s.check()
    assert result == unsat, f"Property 2 failed for k={k}: {result} {s.model()}"

def prove_property3(k):
    # 3. After popping 1 element when count > 0, new count = count-1 >= 0.
    # Negation: count > 0 (and count <= N) but new_count != count-1
    # (unsigned >= 0 is vacuous; the arithmetic equality is the content,
    #  and count-1 as unsigned is >= 0 iff no underflow beyond count).
    # We also assert the invariant count <= N is preserved.
    n_val = 1 << k
    N = BitVecVal(n_val, 32)
    head = BitVec("head", 32)
    tail = BitVec("tail", 32)
    count = tail - head
    new_head = head + BitVecVal(1, 32)   # wrapping pop
    new_count = tail - new_head

    s = Solver()
    s.add(ULE(count, N))
    s.add(UGT(count, BitVecVal(0, 32)))   # count > 0, pop enabled
    # Negated safety: new_count != count-1 OR new_count > N (invariant broken)
    s.add(z3.Or(new_count != count - BitVecVal(1, 32),
                UGT(new_count, N)))
    result = s.check()
    assert result == unsat, f"Property 3 failed for k={k}: {result} {s.model()}"

def main():
    for k in range(1, 32):
        prove_property1(k)
        prove_property2(k)
        prove_property3(k)
    print("PROOF_VERIFIED")

if __name__ == "__main__":
    main()
# Viva Guide (apne liye, repo mein rakhna ya hata dena)

Demo ka order: slider + core dropdown dikhao → **Allocate now** (RAM gauge upar jaye) → Load → Run (Dashboard tab par cores 100%) → Benchmark → Zero-Copy Proof.

## Sab se zyada poochhe jane wale sawal

**1. GIL kya hai aur aap ne usay kaise bypass kiya?**
GIL ek lock hai jo ek waqt mein sirf ek thread ko Python bytecode chalane deta hai. Threads se CPU-bound kaam parallel nahi hota. Maine `multiprocessing.Pool` use kiya: har worker alag process hai, uska apna interpreter aur apna GIL, isliye har core par asli parallelism milta hai.

**2. Zero-copy ka matlab kya hai? Normal multiprocessing mein kya masla hai?**
Normal `Pool.map(f, array)` array ko pickle karta hai, pipe se bhejta hai, har worker mein copy banti hai: time aur p guna memory zaya. Maine `shared_memory` mein buffer ek dafa banaya. Workers ko sirf naam, shape aur dtype milta hai (**102 bytes**) aur woh usi physical RAM par NumPy view bana lete hain. Proof tab: 268 MB ke muqable mein 102 bytes, aur ~10x tez.

**3. Workers ko data kaise milta hai agar pickle nahi hota?**
`SharedMemory(name=...)` se attach hote hain. `_attach()` function (shared_engine.py) har worker mein ek dafa mapping banata hai aur cache kar leta hai.

**4. Thread-safe / race condition kaise handle ki?**
Do tareeqe: (a) har chunk alag `[start, end)` slice hai, to do workers ek hi byte kabhi nahi likhte, lock ki zaroorat hi nahi. (b) progress counter sab ka shared hai, to `with lock: counter += n` kiya, warna read-modify-write mein updates kho jate. Har run ke baad `counter == N` check hota hai.

**5. Chunking kaise ki? Dynamic ya static?**
`even_chunks()` contiguous blocks banata hai jin ka size 1 se zyada nahi farq karta. `4 x p` chunks hain aur `map_async(..., chunksize=1)`, to jo worker pehle free ho wohi agla chunk uthata hai. Yeh dynamic scheduling hai. Static (sirf p chunks) mein ek slow core sab ko rok deta.

**6. map_async kyun, map kyun nahi?**
`map_async` non-blocking hai: main thread har 100 ms progress, cancel aur worker crash check karta hai. `map` block kar deta aur progress bar/cancel mumkin na hoti.

**7. Speedup aur efficiency?**
S = T1/Tp, E = S/p. Ideal S = p, E = 100%. Mere results (2-core machine): p=2 par S=1.85, E=92.6%. p=4 par S=1.83, E=45.9% kyunke machine mein sirf 2 cores hain.

**8. Efficiency kam kyun hoti hai?**
Amdahl's law (serial hissa), shared memory bandwidth, hyper-threading, scheduling overhead, aakhri chunk par load imbalance. Aur jab p > physical cores ho to processes time-share karte hain.

**9. T1 mein sirf 1 core kaise ensure kiya?**
NumPy/BLAS khud multi-thread hota hai. `OMP_NUM_THREADS=1` waghera set kiye (main.py), warna "1 core" asal mein sab cores use karta.

**10. Timing mein process start-up shamil hai?**
Nahi. Pool pehle bana aur warm-up hua, `perf_counter()` uske baad shuru hota hai, taake sirf compute naapa jaye.

**11. spawn kyun, fork kyun nahi?**
Windows aur macOS par spawn hi default hai. Maine har jagah spawn rakha taake behaviour same ho. Is wajah se `if __name__ == "__main__"` guard zaroori hai (main.py).

**12. GUI freeze kyun nahi hoti?**
Heavy kaam background thread mein hai. Woh widgets ko touch nahi karta, `queue.Queue` mein message dalta hai; Tk main loop har 100 ms queue khali karta hai. Tkinter thread-safe nahi hai, isliye yeh pattern zaroori hai.

**13. RAM slider sirf number hai ya asli allocation?**
Dono: (a) hard budget: dataset slider se bara ho to app refuse karti hai. (b) **Allocate now** asli `SharedMemory` block banata hai aur pages parallel workers se touch (commit) karwata hai, to RAM gauge asal mein upar jata hai.

**14. Memory leak kaise rokte ho?**
Shared memory process ke marne ke baad bhi OS mein reh sakti hai. Isliye `close()` + `unlink()` error, cancel aur window close, har case mein hota hai. `selftest.py` leak check karta hai.

**15. Kya 500 images ek saath RAM mein fit hoti hain?**
500 x 1920x1080x3 = 2.96 GB (input) + 62 MB (output). Is liye RAM mein rakhna disk I/O khatam kar deta hai.

**16. Agar 4K ya zyada images chunein aur RAM kam ho?**
`check_capacity()` pehle hi MemoryError de deta hai (slider budget aur OS ki free RAM, 512 MB OS ke liye bachi hui), swap ya crash nahi hota.

**17. Matrix workload mein kya hota hai?**
N x 256 float32 matrix, har row par 4 baar `tanh(X @ W)` aur standardisation: feature transformation. Workers apni row range parhte hain aur output buffer mein likhte hain.

## Agar poochhein "isme kya improve ho sakta hai"
GPU offload, NUMA-aware chunking, `shared_memory` ki jagah memory-mapped files bohat bare datasets ke liye, work-stealing queue.

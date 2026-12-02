# Developer Journal — 01-12-2026
**Topic:** `@dataclass` vs. Pydantic vs. Manual `__slots__` Classes (Boilerplate & Profiling)  
**Context:** `src/budgetick/data.py`

---

## Decision Log
- **Choice:** Used `@dataclass(frozen=True, slots=True)` instead of Pydantic `BaseModel` for `GridMap`, `Scenario`, and `ManifestEntry`.
- **Reasoning:** This module is an internal domain data parser reading local benchmark files—not a web API boundary (like FastAPI) handling untrusted external JSON. It needs zero external dependencies, native NumPy array support, and minimal object instantiation overhead.

---

## Open Question
> *"Even `@dataclass` comes with hidden boilerplate like `__init__`, `__repr__`, and `__eq__`. Isn't that going to mess up profiling? Is making the class manually with `__init__` and `__slots__` better?"*

### Short Answer
**No after some digging, I learned it will not mess up the profiling, and writing the class manually will not make it faster.** 

### Under the Hood: How `@dataclass` Actually Works
1. **Compile-Time Code Generation (Zero Runtime Overhead):**  
   `@dataclass` is a decorator that runs **once** when Python first imports `data.py`. It dynamically generates standard Python methods (`__init__`, `__repr__`, `__eq__`) and attaches them to the class—generating the exact same bytecode I would write by hand. Once imported, there is no "dataclass wrapper" running during object creation.
2. **`__repr__` and `__eq__` Are Inert Unless Called:**  
   Simply existing on the class costs zero CPU during instantiation. `__repr__` only runs if I print/log the object, and `__eq__` only runs if I compare two instances with `==`.
3. **What About Profiling (`cProfile` / `py-spy`)?**  
   - In a profiler, `@dataclass(slots=True)` shows up simply as `Scenario.__init__`—identical to a hand-written class.
   - The *only* minor difference is `frozen=True`: to prevent mutation after initialization, `frozen=True` uses `object.__setattr__` inside `__init__`, which adds a tiny fraction of a microsecond per instantiation compared to mutable `self.x = x` assignments. Even across 100,000 scenarios, this is typically a few milliseconds total.
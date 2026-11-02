Experimental (`gufo/ext/experimental/admission_query.hpp`): publishes
`hip::QueryAdmissionMemory`, `AdmissionMemory` and the snapshot and admission
host-margin constants so a runner can read the memory a state-capacity check may
count on. On a Windows integrated GPU it adds the OS video-memory budget
(through a run-time-loaded `dxgi.dll`) to `hipMemGetInfo`'s figure; elsewhere it
returns HIP's figure unchanged. The transitive closure adds
`src/core/platform/gpu_budget.hpp`.

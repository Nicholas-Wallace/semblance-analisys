#####################################################
## funções para auxiliar na leitura do arquivo .su ##
#####################################################

function read_su(path::AbstractString; endian=:big)
           T = endian === :big ? UInt8 : UInt8 # just marker; use ntoh/hton logic below
           open(path, "r") do io
               traces = NamedTuple[]
               while !eof(io)
                   hdr = read(io, 240)
                   length(hdr) < 240 && break

                   get_i16(o) = reinterpret(Int16, hdr[o+1:o+2])[1] |> (endian === :big ? ntoh : ltoh)
                   get_i32(o) = reinterpret(Int32, hdr[o+1:o+4])[1] |> (endian === :big ? ntoh : ltoh)

                   ns = Int(get_i16(114)) # bytes 115-116, 0-based in file -> 114 here
                   dt = Int(get_i16(116))
                   tracl = Int(get_i32(0))
                   tracr = Int(get_i32(4))
                   fldr  = Int(get_i32(8))
                   tracf = Int(get_i32(12))
                   offset = Int(get_i32(36))
                   sx = Int(get_i32(72))
                   gx = Int(get_i32(80))

                   data_u32 = Vector{UInt32}(undef, ns)
                   read!(io, data_u32)
                   data = reinterpret(Float32, endian === :big ? ntoh.(data_u32) : ltoh.(data_u32))
                   # copy to plain Float32 vector
                   samples = Float32.(data)

                   push!(traces, (; tracl, tracr, fldr, tracf, ns, dt, offset, sx, gx, samples))
               end
               traces
           end
       end

function create_matrix(data::Vector{NamedTuple})

  nrows = length(data[1].samples)
  ncolumns = length(data)
  matrix = Matrix{Float32}(undef, nrows, ncolumns)
  for (i, trace) in enumerate(data)
    matrix[:, i] = trace.samples
  end

  return matrix
end

# The Gmsh 2.2 writer shared by the test helpers (each face in its physical group).

function mesh_file(io,mesh)
    println(io,"\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$Nodes\n",length(mesh.vertices))
    for (i,v) in enumerate(mesh.vertices)
        println(io,i," ",join(v," "))
    end
    println(io,"\$EndNodes\n\$Elements\n",length(mesh.faces))
    for (i,f) in enumerate(mesh.faces)
        println(io,i," 2 2 ",mesh.physical_tags[i]," ",mesh.physical_tags[i]," ",join(f," "))
    end
    println(io,"\$EndElements")
    flush(io)
end
